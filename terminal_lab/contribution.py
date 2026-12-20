"""V56 paired study. Remove score terms while holding recorded finalist pools fixed."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from continual_lab import response
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import onset, robot

MODES = ('base', 'pose', 'onset', 'full')
COMPARISONS = {
    'combined': ('base', 'full'),
    'onset_given_pose': ('pose', 'full'),
    'pose_given_onset': ('onset', 'full'),
    'pose_alone': ('base', 'pose'),
    'onset_alone': ('base', 'onset'),
}
TOLERANCE = 2.e-11


def same(actual, expected, label):
    if (np.shape(actual) != np.shape(expected) or not np.all(np.isfinite(actual))
            or not np.allclose(actual, expected, rtol=0., atol=TOLERANCE)):
        raise ValueError('Invalid logged '+label)


def cost_terms(row, goal, remaining):
    """Invert the yaw/translation correction to recover the original terminal miss."""
    original = np.asarray(row['base_pose'], float)
    path = np.asarray(row['path'], float)
    edit = np.asarray(row['correction'], float)
    scores = np.asarray(row['event_p'], float)
    peaks = np.asarray(row['raw_peaks_mm'], float)
    commands = np.asarray(row['commands'], float)
    base = float(row['base_cost_m'])
    length = len(path)
    if (not 0 < length <= remaining or path.shape != (length, 3, 7) or original.shape != (3, 7)
            or edit.shape != (3,) or scores.shape != (3,) or commands.shape != (length, 5)
            or peaks.shape != (5, length) or (peaks < 0).any() or type(row['feasible']) != bool
            or row['body'] not in (0, 1, 2)
            or any(not np.isfinite(v).all() for v in (base, path, original, commands, scores, edit, peaks))):
        raise ValueError('Malformed finalist')
    same(path[0, 1:], original[1:], 'neighbor correction')
    same(path[0, 0, :2], original[0, :2]+edit[:2], 'first position')
    if row['body'] == 0:
        if (scores < 0.).any() or (scores > 1.).any():
            raise ValueError('Invalid onset score')
        same(scores.sum(), 1., 'score normalization')
        c, s = np.cos(edit[2]), np.sin(edit[2])
        displacement = path[-1, 0, :2]-path[0, 0, :2]
        terminal = original[0, :2]+np.array([[c, s], [-s, c]])@displacement
        prior = np.linalg.norm(terminal-goal)
        revised = np.linalg.norm(path[-1, 0, :2]-goal)
        def credit(distance):
            return max(0., min(1., (.012-distance)/.006))
        pose = (.92 if remaining <= 2 else .55)*(revised-prior)-.007*(credit(revised)-credit(prior))
        pressure = max(0., min(1., (peaks[:, 0].max()-6.)/12.))
        risk = (.001+.006*pressure)*(scores[2]+.38*scores[1])
    else:
        same(edit, np.zeros(3), 'obstacle edit')
        same(scores, np.zeros(3), 'obstacle scores')
        risk = pose = 0.
    same(row['onset_cost_m'], risk, 'onset cost')
    same(row['cost_m'], base+pose+risk, 'total cost')
    return np.array([base, base+pose, base+risk, base+pose+risk])


def forecast_check(plan, observed, prior_impulse, models):
    """Recompute both neural outputs from the saved pre-action inputs."""
    target = [r for r in plan['horizon']['finalists'] if r['body'] == 0]
    if not target:
        return
    cmd = np.array([r['commands'][0] for r in target])
    nominal = np.array([r['base_pose'] for r in target])
    x, basis = response.features(observed, cmd, nominal, plan['estimated_friction'],
                                 plan['estimated_mass'], prior_impulse)
    _, edit = response.predict(models['pose'], x, basis, 'full')
    event = onset.predict(models['onset'], x)
    same([r['correction'] for r in target], edit, 'V55 pose output')
    same([r['event_p'] for r in target], event, 'V54 onset output')


def contrast(pool, costs, winners, a, b):
    old, new = winners[a], winners[b]
    x, y = (np.asarray(pool[j]['commands'][0], float) for j in (old, new))
    different = bool(np.any(x != y))
    return dict(queue=bool(old != new), command=different,
                body=bool(pool[old]['body'] != pool[new]['body']),
                shift_mm=float(1000*np.linalg.norm((x-y)[:4].reshape(2, 2), axis=1).max()),
                duration_ms=float(1000*abs(x[4]-y[4])),
                before_gap_mm=float(1000*(costs[new, a]-costs[old, a])),
                after_gap_mm=float(1000*(costs[old, b]-costs[new, b])))


def decision(plan, goal, remaining):
    """Compare four rankings in exactly the same feasible set and candidate order."""
    horizon = plan['horizon']
    pool, log = horizon['finalists'], horizon['learning']
    costs = np.array([cost_terms(row, goal, remaining) for row in pool])
    valid = [i for i, row in enumerate(pool) if row['feasible']]
    if log['mode'] != 'full' or log['joint'] != (remaining == 2):
        raise ValueError('Expected V56 full controller')
    if not valid:
        if (plan['commands'] or horizon['selected'] is not None or log['before'] is not None
                or log['changed'] or log['reranked']):
            raise ValueError('Changed an infeasible decision')
        return None
    winners = [min(valid, key=lambda j: costs[j, col]) for col in range(len(MODES))]
    original, chosen = winners[0], winners[-1]
    if (log['before'] != original or horizon['selected'] != chosen
            or plan['commands'] != pool[chosen]['commands']):
        raise ValueError('Winner disagrees with the recorded policy')
    same(plan['cost_m'], costs[chosen, -1], 'winner cost')
    contrasts = {key: contrast(pool, costs, winners, MODES.index(a), MODES.index(b))
                 for key, (a, b) in COMPARISONS.items()}
    both = contrasts['combined']
    if log['changed'] != both['command'] or log['reranked'] != both['queue']:
        raise ValueError('Incorrect intervention flags')
    alternatives = [j for j in valid if pool[j]['commands'][0] != pool[chosen]['commands'][0]]
    margin = min((1000*(costs[j, -1]-costs[chosen, -1]) for j in alternatives), default=None)
    return dict(remaining=remaining, pool=len(pool), feasible=len(valid),
                distinct_commands=len({tuple(pool[j]['commands'][0]) for j in valid}),
                winners=dict(zip(MODES, winners)), margin_mm=None if margin is None else float(margin),
                winner_costs_mm={str(i): (1000*costs[i]).tolist() for i in sorted(set(winners))},
                contrasts=contrasts)


def outcome(folder, mode, case, initial, goal):
    with np.load(folder/f'{mode}-{case:03d}.npz', allow_pickle=False) as z:
        np.testing.assert_allclose(z['initial'], initial, atol=1.e-7, rtol=0.)
        same(z['goal'], goal, 'task goal')
        xy = z['state'][:, :, :2].astype(float)
        if int(z['ticks'][-1]) != len(xy)-1 or not np.isfinite(xy).all():
            raise ValueError('Incomplete executed trajectory')
        error = np.linalg.norm(xy[-1, 0]-goal)
        drift = np.linalg.norm(xy[:, 1:]-xy[0, 1:], axis=-1).max()
    return dict(success=bool(error <= .010 and drift <= .020), final_mm=float(error*1000),
                peak_mm=float(drift*1000))


def models():
    return dict(pose=response.load(robot.MODEL)['full'], onset=onset.load(robot.ONSET)['balanced'])


def inspect(folder, split, case, layout, nets):
    """Study the full controller. Paired V46 outcomes provide descriptive context only."""
    initial, goal = layout[:2]
    actual = outcome(folder, 'full', case, initial, goal)
    baseline = outcome(folder, 'v46', case, initial, goal)
    stem = folder/f'full-{case:03d}'
    logs = read(stem.with_suffix('.json'))
    if (logs['case'], logs['mode'], logs['split']) != (case, 'full', split):
        raise ValueError('Unexpected V56 trial')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as data:
        actions, observed = data['actions'], data['observed']
    if len(observed) != len(actions)+1 or len(logs['plans']) not in (len(actions), len(actions)+1):
        raise ValueError('Missing decision history')
    rows, stopped, count = [], 0, 0
    for k, plan in enumerate(logs['plans']):
        if 'horizon' not in plan:
            if k and (k < len(actions) or plan['commands']):
                raise ValueError('Executed stroke without a review')
            continue
        if not 1 <= k < robot.BUDGET:
            raise ValueError('Search outside the action budget')
        forecast_check(plan, observed[k], logs['hand_impulse_Ns'][k-1], nets)
        row = decision(plan, goal, robot.BUDGET-k)
        count += len(plan['horizon']['finalists'])
        if row is None:
            if k != len(actions):
                raise ValueError('Infeasible command executed')
            stopped += 1
        else:
            np.testing.assert_allclose(plan['commands'][0], actions[k], atol=1.e-7, rtol=0.)
            rows.append(dict(stroke=k, **row))
    if len(rows) != max(len(actions)-1, 0):
        raise ValueError('Incomplete post-probe coverage')
    result = ('both' if baseline['success'] else 'gained') if actual['success'] else (
        'lost' if baseline['success'] else 'neither')
    return dict(split=split, case=case, actual=actual, baseline=baseline, result=result,
                infeasible=stopped, finalists=count, decisions=rows)


def summary(cases, remaining=None):
    rows = [(i, d) for i, case in enumerate(cases) for d in case['decisions']
            if remaining is None or d['remaining'] == remaining]
    counts = {}
    for name in COMPARISONS:
        changes = [(i, d['contrasts'][name]) for i, d in rows]
        changed = [(i, c) for i, c in changes if c['command']]
        gains = [c['after_gap_mm'] for _, c in changed]
        counts[name] = dict(queue=sum(c['queue'] for _, c in changes), command=len(changed),
                            layouts=len({i for i, _ in changed}), body=sum(c['body'] for _, c in changes),
                            larger_shift=sum(c['shift_mm'] >= 1. or c['duration_ms'] >= 1. for _, c in changed),
                            median_gain_mm=float(np.median(gains)) if gains else None)
    interactions = dict(onset_only=0, pose_only=0, both_needed=0, either_suffices=0, cancelled=0, stable=0)
    for _, item in rows:
        delta = item['contrasts']
        risk, pose = (delta[k]['command'] for k in ('onset_given_pose', 'pose_given_onset'))
        if delta['combined']['command']:
            key = ('both_needed' if pose else 'onset_only') if risk else (
                'pose_only' if pose else 'either_suffices')
        else:
            key = 'cancelled' if risk or pose else 'stable'
        interactions[key] += 1
    return dict(layouts=len(cases), with_decision=len({i for i, _ in rows}), decisions=len(rows),
                contestable=sum(d['distinct_commands'] >= 2 for _, d in rows),
                contrasts=counts, interactions=interactions)


def run(root, publish=False):
    destination = root/'contribution.json'
    if publish and destination.exists():
        raise FileExistsError(destination)
    nets = models()
    modes, specs, schedule = robot.protocol('paired')
    cases, inputs = [], {}
    for level in ('low', 'high'):
        folder = root/'paired'/level
        cfg = read(folder/'manifest.json')
        expected = [f'{mode}-{i:03d}' for i in range(specs[level][1]) for mode in modes]
        if (cfg['block'] != 'paired' or cfg['split'] != level or cfg['seed'] != specs[level][0]
                or cfg['recordings'] != expected or cfg['modes'] != list(modes)
                or cfg['onset_sha256'] != digest(robot.ONSET) or cfg['model_sha256'] != digest(robot.MODEL)):
            raise ValueError('Incomplete V56 paired evaluation or wrong weights')
        for i, layout in enumerate(schedule(level)):
            cases.append(inspect(folder, level, i, layout, nets))
        inputs[level] = {k: digest(folder/k) for k in ['manifest.json']+[
            name+'.'+ext for name in expected for ext in ('npz', 'json')]}
    if len(cases) != 108:
        raise ValueError('Expected 108 paired layouts')
    report = dict(inputs=inputs, order=list(MODES), overall=summary(cases),
                  infeasible=sum(c['infeasible'] for c in cases), finalists=sum(c['finalists'] for c in cases),
                  by_remaining={str(i): summary(cases, i) for i in range(1, robot.BUDGET)},
                  by_split={s: summary([c for c in cases if c['split'] == s]) for s in ('low', 'high')},
                  by_outcome={s: summary([c for c in cases if c['result'] == s])
                              for s in ('both', 'gained', 'lost', 'neither')},
                  by_success={k: summary([c for c in cases if c['actual']['success'] == ok])
                              for k, ok in [('pass', True), ('fail', False)]}, cases=cases)
    if publish:
        save(destination, report)
    else:
        compare(report, read(destination), 'V56 fixed-pool score interventions')
    print(report['overall'])
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    run(args.root, args.publish)
