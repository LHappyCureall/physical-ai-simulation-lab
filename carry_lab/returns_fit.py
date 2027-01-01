"""V165. Learn the intervention effect of a third command under physical follow-up."""
from argparse import ArgumentParser

import numpy as np

from choice_lab import returns_fit as actor
from evidence_lab import returns_fit as safety
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import returns as model
from .interventions import motion

SOURCE = model.ROOT.parent/'branches/audit.json'
REPORT = model.ROOT/'fit.json'
SEED = 165013
GAMMA = .92
RIDGE = 1.5


def reward(arm):
    """Immediate progress, discounted later progress and an undiscounted terminal score."""
    seq = arm['steps']
    path = np.asarray(arm['trajectory_mm'], float)
    if (not 1 <= len(seq) == arm['future'] <= 3 or path.shape != (len(seq)+1,)
            or not np.isfinite(path).all() or (path < 0.).any()):
        raise ValueError('Incomplete trajectory')
    peak = 0.
    tick = -1
    gain = []
    for j, step in enumerate(seq):
        d, z, u, v = (step[k] for k in ('gap_mm', 'peak_mm', 'along_mm', 'side_mm'))
        if (step['push'] != j+3 or step['tick'] <= tick or z < peak
                or not np.isfinite([d, z, u, v, step['tick']]).all()
                or abs(d-path[j+1]) > 1.e-5 or abs(d-np.hypot(u, v)) > 1.e-5):
            raise ValueError('Invalid stop or drift history')
        # Allow up to 30 mm of progress per remaining stroke when pricing residual reach.
        short = max(0., u-10.-30.*(2-j))
        score = (.16*np.tanh((path[j]-d)/35.)-.08*np.tanh(abs(v)/18.)
                 -.10*np.tanh(short/20.)-.10*np.clip((z-12.)/8., 0., 1.))
        gain.append(GAMMA**j*score)
        peak, tick = z, step['tick']
    final = arm['final_mm']
    if (not np.isfinite([final, arm['peak_mm']]).all() or abs(d-final) > 1.e-5
            or abs(peak-arm['peak_mm']) > 1.e-5 or arm['breach'] != (arm['peak_mm'] > 20.)
            or arm['success'] != (final <= 10. and not arm['breach'])):
        raise ValueError('Mismatched terminal outcome')
    last = float(arm['success'])-.80*arm['breach']-.35*np.tanh(max(0., final-10.)/20.)
    return np.array([gain[0], sum(gain[1:]), last])


def components(group):
    """Remove the shared state intercept separately from all three return components."""
    y = np.array([[reward(a) for a in r['arms']] for r in group['rows']])
    for r in group['rows']:
        a, b = r['arms']
        if abs(a['trajectory_mm'][0]-b['trajectory_mm'][0]) > 1.e-6:
            raise ValueError('Different initial gap')
    return dict(group, parts=y, delta=(y[:, 1]-y[:, 0]).sum(1))


def groups(rows):
    # V162 partitions by physical source before filtering preflight replacements.
    return [components(g) for g in safety.groups(rows)]


def historical():
    """Reconstruct older stop labels from raw states. V164 has overlapping prefixes and is excluded."""
    history, inputs = safety.historical()
    root = model.ROOT.parents[1]
    key = 'evidence/branches/audit.json'
    inputs[key] = digest(root/key)
    old = read(root/key)
    archive = []
    for g in safety.groups(old['rows']):
        if g['stage'] == 'holdout' or not g['target'] or len(g['rows']) < 2:
            continue
        for r in g['rows']:
            for j, arm in enumerate(r['arms']):
                stem = f"{r['split']}/full-{2*r['index']+j:03d}.npz"
                file = (root/key).parent/stem
                if digest(file) != old['files'][stem]:
                    raise ValueError('Modified historical trajectory')
                with np.load(file, allow_pickle=False) as z:
                    arm['steps'] = motion(z, 2)
                    arm['trajectory_mm'][-1] = arm['steps'][-1]['gap_mm']
        archive.append(components(dict(g, key='v161/'+g['key'])))
    return history, inputs, archive


def train(memory, history, seed, single=False):
    """Randomize by layout. Preserve execution-wise covariance across score components."""
    if len(memory) < 4 or any(g['stage'] != 'train' or not g['target'] or
                             len(g['rows']) != 2 for g in memory):
        raise ValueError('Require replicated training pairs')
    if len({g['rows'][0]['prefix'] for g in memory}) != len(memory):
        raise ValueError('Duplicate training start')
    rng = np.random.default_rng(seed)
    n = len(memory)
    x = np.stack([g['x'] for g in memory])
    stop = 1 if single else 2
    parts = np.stack([g['parts'][:stop, 1]-g['parts'][:stop, 0] for g in memory])
    labels = parts.sum(2)
    noise = np.zeros(n) if single else labels.std(1, ddof=1)
    flat = x.reshape(-1, 65)
    d = np.diff(model.design(flat).reshape(n, 2, -1), axis=1)[:, 0]
    bag = rng.integers(0, n, (model.MEMBERS, n))
    # Match the bootstrap across controls. Only the full actor may see second-run outcomes.
    run_ids = rng.integers(0, 2, bag.shape)
    if single:
        run_ids.fill(0)
    y = parts[bag, run_ids]
    a = d[bag]
    weight = 1./(1.+(noise[bag]/.60)**2)
    wt = (weight[:, :, None]*a).transpose(0, 2, 1)
    critic = np.linalg.solve(wt@a+RIDGE*np.eye(model.DIM), wt@y)
    policy, objective = actor.solve(a, y.sum(2)*weight)
    costs = np.stack([safety.observed(g)[:stop].mean(0) for g in memory])
    guard = safety.guard(history+list(zip(x, costs, strict=True)), rng)
    net = dict(critic=critic, actor=policy, contexts=np.stack([model.context(pair[0]) for pair in x]),
               repeat_sd=noise, guard=guard, contacts=model.coordinates(flat), cost=costs.ravel(),
               scale=np.array(1.))
    _, upper = model.risk(net, flat)
    exposure = ((1.+model.high(flat))*upper).reshape(n, 2)
    projection = safety.project(d@critic.mean(0).sum(1), exposure[:, 1]-exposure[:, 0])
    net['price'] = np.array(projection['price'])
    pi = np.array(projection['alternative_probability'])
    projection.update(objective=objective, measured_gain=float(np.mean(pi*labels.mean(1))),
                      measured_breach_change=float(np.mean(pi*(costs[:, 1]-costs[:, 0]))))
    return net, projection


def evaluate(net, cases, mode='full', first_only=False):
    """A pairwise diagnostic from assigned arms. The online MPC also compares planning costs."""
    rows = []
    for g in cases:
        pred = (model.estimates(net, g['x'], mode) if g['target'] else
                [model.default('other body') for _ in range(2)])
        b = pred[1]
        pick = int(b['excess'] > 0.)
        for j, r in enumerate(g['rows']):
            if first_only and r['repeat']:
                continue
            a, selected = r['arms'][0], r['arms'][pick]
            rows.append(dict(split=r['split'], source=r['source'], push=3, repeat=r['repeat'],
                             stage=g['stage'], holdout=r['holdout'], target=g['target'], key=g['key'],
                             index=r['index'], support=b['support'], choice=pick, mean=b['mean'],
                             sd=b['sd'], margin=b['margin'], confidence=b['confidence'],
                             greedy=int(b['mean'] > 0.), actual=float(g['delta'][j]), baseline=a['success'],
                             selected=selected['success'], prior_breach=a['breach'], breach=selected['breach'],
                             restricted=b['restricted'], high=bool(g['x'][0, 1] >= .355), reason=b['reason'],
                             risk=[s['contact_risk'] for s in pred], upper=[s['risk_upper'] for s in pred],
                             predicted=[b[k] for k in ('immediate', 'future', 'terminal')],
                             outcomes=[arm['breach'] for arm in r['arms']],
                             components=g['parts'][j].tolist(), returns=g['parts'][j].sum(1).tolist()))
    return rows


def floor(rows):
    """Equal-weight mean of the worse observed gain per start, including abstentions."""
    by_start = {}
    for r in rows:
        by_start.setdefault(r['key'], []).append(r['actual']*r['choice'])
    return float(np.mean([min(v) for v in by_start.values()]))


def retention(previous, current):
    result = actor.retention(previous, current)
    change = floor(current)-floor(previous)
    result.update(floor_change=change, accepted=result['accepted'] and change >= -1.e-12)
    return result


def select(cases, archive, history, single):
    targets = [g for g in archive+cases if g['target'] and len(g['rows']) == 2]
    trainable = [g for g in targets if g['stage'] == 'train']
    cal = [g for g in targets if g['stage'] == 'calibration']
    if not any(not g['key'].startswith('v161/') for g in cal):
        raise ValueError('No complete calibration targets')
    chosen = None
    retained = None
    accepted = 0
    stages = []
    for k in range(1, actor.ROUNDS+1):
        memory = [g for g in trainable if g['key'].startswith('v161/') or g['first_round'] <= k]
        net, projection = train(memory, history, SEED+k, single)
        if retained is None:
            retained = evaluate(net, cal, 'norl', first_only=single)
        candidates = []
        for scale in model.SCALES:
            trial = evaluate(dict(net, scale=np.array(scale)), cal, first_only=single)
            candidates.append(dict(scale=scale, metrics=actor.metrics(trial), floor=floor(trial),
                                   retention=retention(retained, trial)))
        best = max(candidates, key=lambda c: (c['retention']['accepted'], c['floor'],
                                              c['metrics']['return_gain'], -abs(c['scale']-1.)))
        net['scale'] = np.array(best['scale'])
        if best['retention']['accepted']:
            chosen, accepted = net, k
            retained = evaluate(net, cal, first_only=single)
        stages.append(dict(round=k, memory=[g['key'] for g in memory],
                           calibration=[g['key'] for g in cal], projection=projection,
                           candidates=candidates, scale=best['scale'], retention=best['retention'],
                           latest_accepted=accepted))
    # A rejected research challenger may be evaluated but cannot qualify for deployment.
    return net if chosen is None else chosen, stages, accepted


def summarize(details):
    partitions = {}
    for stage in ('train', 'calibration', 'holdout'):
        part = [r for r in details if r['stage'] == stage]
        target = [r for r in part if r['target']]
        partitions[stage] = dict(**actor.metrics(part), floor=floor(part),
                                 repeats=safety.repeat_metrics(target), risk=safety.risk_metrics(target),
                                 high_friction=safety.risk_metrics([r for r in target if r['high']]))
    return partitions


def fit(rows, history, archive):
    cases = groups(rows)
    if not any(g['stage'] == 'holdout' and g['target'] for g in cases):
        raise ValueError('Missing held-out targets')
    prefixes = {r['prefix'] for r in rows}
    if any(g['rows'][0]['prefix'] in prefixes for g in archive):
        raise ValueError('Rehearsal overlaps new decisions')
    net, stages, k = select(cases, archive, history, False)
    single, controls, j = select(cases, archive, history, True)
    details = evaluate(net, cases)
    report = dict(seed=SEED, members=model.MEMBERS, gamma=GAMMA, ridge=RIDGE, stages=stages,
                  retention_ok=k > 0, retained_round=k, historical_layouts=len(history),
                  rehearsal_layouts=len(archive), partitions=summarize(details), rows=details,
                  norepeat=dict(stages=controls, retained_round=j,
                                partitions=summarize(evaluate(single, cases))))
    return dict(full=net, norepeat=single), report


def run(publish=False):
    if publish and (model.WEIGHTS.exists() or REPORT.exists()):
        raise FileExistsError(REPORT)
    source = digest(SOURCE)
    history, inputs, archive = historical()
    networks, report = fit(read(SOURCE)['rows'], history, archive)
    if source != digest(SOURCE):
        raise ValueError('Changed intervention audit')
    if publish:
        model.ROOT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model.WEIGHTS, **model.pack(networks))
    model.load.cache_clear()
    stored = model.pack(model.load())
    for name, a in model.pack(networks).items():
        np.testing.assert_allclose(a, stored[name], atol=1.e-9, rtol=0.)
    report.update(source=source, history=inputs, weights=digest(model.WEIGHTS))
    if publish:
        save(REPORT, report)
    else:
        compare(report, read(REPORT), 'V165 multi-step policy')
    print('Memory sizes', [len(s['memory']) for s in report['stages']], 'retained', report['retained_round'])
    print('Holdout', report['partitions']['holdout'])
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    run(**vars(cli.parse_args()))
