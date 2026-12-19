"""Apply both frozen V39 critics to the same strokes chosen by V40 Full.

An off-policy forecast comparison only. Both models get the logged first
central world-model forecast. Neither sees the outcome before prediction.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.arm_score import _hand_impulses
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import HZ
from pose_lab.audit import compare, read
from sequence_lab.score import _check_log
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import critic
from .robot import BLOCKS, BUDGET, MODEL, protocol
from .score_metrics import calibration, measurements


BOOTSTRAP, SEED = 5000, 40095
NAMES = ('no_event', 'weights')


def frozen(folder):
    out = {}
    for key in NAMES:
        path = Path(folder)/f'{key}.npz'
        if digest(path) != read(path.with_suffix('.json'))['sha256']:
            raise ValueError('V39 checkpoint differs from training record')
        out[key] = critic.load(path)
        if bool(out[key]['events']) != (key == 'weights'):
            raise ValueError('Swapped ablation checkpoints')
    return out


def predict_both(models, x):
    """x[35] is the central predicted displacement in units of 20 mm, clipped at 3."""
    rows = []
    for i in range(len(x)):
        row = dict(forecast_drift_mm=float(20.*x[i, 35]))
        for key in NAMES:
            q, risk, event = critic.predict(models[key], x[i:i+1])
            row[key] = dict(q=float(q[0]), risk=float(risk[0]))
            if key == 'weights':
                row['contact_probability'] = float(event[0])
        rows.append(row)
    return rows


def decision(models, pose, origin, goal, history, plan):
    """The caller supplies only completed strokes and this decision's log."""
    trace = plan['horizon']
    idx = trace['selected']
    if not history or type(idx) is not int or not 0 <= idx < len(trace['finalists']):
        raise ValueError('Expected a selected, post-probe action')
    selected = trace['finalists'][idx]
    if (not selected['feasible'] or plan['commands'] != selected['commands']
            or plan['predicted'] != selected['path']
            or any(selected[k] != trace[k] for k in ('q', 'risk', 'body'))):
        raise ValueError('Inconsistent selected forecast')
    first, predicted = np.asarray(plan['commands'][:1]), np.asarray(plan['predicted'][:1])
    remaining = BUDGET-len(history)
    x = critic.features(pose, origin, goal, remaining, first, predicted, history)
    row, = predict_both(models, x)
    # The online network used batched float32 GEMM. One-row CPU inference
    # can differ by a few final digits even on the original machine.
    actual = np.array([row['weights'][k] for k in ('q', 'risk')])
    logged = np.array([trace[k] for k in ('q', 'risk')])
    np.testing.assert_allclose(actual, logged, rtol=0., atol=2.e-6)
    return dict(**row, max_log_delta=float(np.abs(actual-logged).max()), remaining=remaining,
                queue=len(plan['commands']), route=trace['route'], body=trace['body'])


def trial(folder, i, models, scan, goal):
    stem = folder/f'full-{i:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['mode'], log['case']) != ('full', i):
        raise ValueError('Action log does not belong to Full')
    K, T, layout = scan
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        _check_log(z, log, BUDGET)
        np.testing.assert_allclose(z['goal'], goal, atol=1.e-7, rtol=0.)
        np.testing.assert_array_equal(z['K'], K)
        np.testing.assert_array_equal(z['T'], T)
        actions = z['actions']
        rgb, depth = z['rgb'], z['depth']
        impulses = _hand_impulses(z['ticks'], z['paddle'])
        np.testing.assert_allclose(impulses, log['hand_impulse_Ns'], atol=1.e-9, rtol=0.)
        rows, history = [], []
        for k in range(len(actions)):
            pose = estimate(rgb[k], depth[k], K, T, layout, tabletop=True)
            np.testing.assert_allclose(pose, z['observed'][k], atol=1.e-6, rtol=0.)
            if k:
                history.append((last, actions[k-1], pose, impulses[k-1]))
                rows.append(decision(models, pose, history[0][0], z['goal'], history, log['plans'][k]))
            last = pose
        # Full simulator state and contact traces are opened for labels only.
        _, strokes = measurements(z)
    if len(strokes) != len(actions):
        raise ValueError('Invalid stroke count')
    for k, row in enumerate(rows, 1):
        event = strokes[k]['pair_contact']
        row.update(stroke=k+1, peak_mm=strokes[k]['peak_mm'], breach=strokes[k]['peak_mm'] > 20.,
                   contact=event, consecutive=event and strokes[k-1]['pair_contact'])
    brier = None
    if rows:
        brier = {key: float(np.mean([(r[key]['risk']-r['breach'])**2 for r in rows])) for key in NAMES}
        brier['reduction'] = brier['no_event']-brier['weights']
    return dict(case=i, split=log['split'], status=log['status'], brier=brier, actions=rows)


def cohort(folder, block, split, learning=MODEL.parent):
    """Score a complete recording folder, including layouts with no scored actions."""
    folder, learning = Path(folder), Path(learning)
    meta = read(folder/'manifest.json')
    modes, splits, generate = protocol(block)
    layouts = generate(split)
    names = sorted(f'{m}-{k:03d}' for m in modes for k in range(len(layouts)))
    if (meta['block'] != block or meta['split'] != split or meta['seed'] != splits[split][0]
            or meta['hz'] != HZ or meta['stroke_budget'] != BUDGET or sorted(meta['recordings']) != names
            or meta['model_sha256'] != digest(learning/'weights.npz')):
        raise ValueError('Unexpected V40 cohort or frozen critic')
    models = frozen(learning)
    scan = _scan(folder/'scan.npz', meta['scan_sha256'])
    cases = []
    for i, (_, goal, _) in enumerate(layouts):
        record = trial(folder, i, models, scan, goal)
        if record['split'] != split:
            raise ValueError('Wrong friction split')
        cases.append(dict(block=block, **record))
    return cases


def paired(rows):
    """Positive reduction favors the event model. Draw whole layouts together."""
    if not rows:
        return dict(layouts=0, action_weighted=None, layout_weighted=None)
    _, ids = np.unique([r['layout'] for r in rows], return_inverse=True)
    count = np.bincount(ids)
    sample = np.random.default_rng(SEED).integers(len(count), size=(BOOTSTRAP, len(count)))
    losses = np.array([[(r[k]['risk']-r['breach'])**2 for k in NAMES] for r in rows])
    totals = np.column_stack([np.bincount(ids, weights=loss) for loss in losses.T])

    def result(total, weights):
        loss = total.sum(axis=0)/weights.sum()
        delta = total[:, 0]-total[:, 1]
        sims = delta[sample].sum(1)/weights[sample].sum(1)
        return dict(no_event=float(loss[0]), weights=float(loss[1]), reduction=float(loss[0]-loss[1]),
                    ci95=np.percentile(sims, [2.5, 97.5]).tolist())

    return dict(layouts=len(count), action_weighted=result(totals, count),
                layout_weighted=result(totals/count[:, None], np.ones(len(count))))


def summary(rows, detail=True):
    def reliability(name):
        result = calibration([r[name]['risk'] for r in rows], [r['breach'] for r in rows])
        if not detail:
            result.pop('bins')
        return result

    result = dict(actions=len(rows), contacts=sum(r['contact'] for r in rows),
                  **paired(rows), **{k: reliability(k) for k in NAMES})
    if detail:
        result['event'] = calibration([r['contact_probability'] for r in rows],
                                      [r['contact'] for r in rows])
    return result


def strata(rows, target=False):
    # Same definitions across source and target. Additional target-only strata
    # distinguish planning choices and contexts unique to the V40 archive.
    tests = dict(remaining_1_2=lambda r: r['remaining'] <= 2,
                 remaining_3_4=lambda r: r['remaining'] > 2,
                 forecast_0_10_mm=lambda r: r['forecast_drift_mm'] <= 10.,
                 forecast_10_20_mm=lambda r: 10. < r['forecast_drift_mm'] <= 20.,
                 forecast_over_20_mm=lambda r: r['forecast_drift_mm'] > 20.,
                 contact=lambda r: r['contact'], no_contact=lambda r: not r['contact'])
    if target:
        tests.update(queue_1_2=lambda r: r['queue'] <= 2, queue_3_4=lambda r: r['queue'] > 2,
                     consecutive=lambda r: r['consecutive'], obstacle=lambda r: r['body'] != 0,
                     target=lambda r: r['body'] == 0, detour=lambda r: r['route'] == 'detour')
    return {key: summary([r for r in rows if test(r)], detail=False) for key, test in tests.items()}


def mix(rows):
    """Describe input and contact shifts using identical buckets in both archives."""
    return dict(actions=len(rows), pair_contacts=sum(r['contact'] for r in rows),
                earlier=sum(r['remaining'] > 2 for r in rows),
                forecast_drift_mm=np.percentile([r['forecast_drift_mm'] for r in rows],
                                                 [25, 50, 75]).tolist() if rows else None)


def source(models, folder):
    replay = folder/'replay.npz'
    meta = read(folder/'replay.json')
    if digest(replay) != meta['sha256']:
        raise ValueError('Changed V39 source transitions')
    with np.load(replay, allow_pickle=False) as z:
        ids = (z['y'][:, 6] == 2) & (z['y'][:, 5] == 0)
        x, y = z['x'][ids], z['y'][ids]
    rows = predict_both(models, x)
    for r, values in zip(rows, y):
        stem = meta['episodes'][int(values[7])]['source']
        folder_name, recording = stem.rsplit('/', 1)
        r.update(layout=folder_name+'/'+recording.split('-')[-1], remaining=int(values[8]),
                 contact=bool(values[3]), breach=bool(values[1]))
    baseline = summary(rows)
    earlier = read(folder/'scores.json')
    for name in NAMES:
        np.testing.assert_allclose(baseline[name]['brier'], earlier[name]['test']['risk_brier'],
                                   atol=1.e-6, rtol=0.)
    return dict(overall=baseline, strata=strata(rows), mix=mix(rows))


def evaluate(root):
    root = Path(root)
    folder = root/'learning'
    cases = []
    hashes = {f'learning/{k}.npz': digest(folder/f'{k}.npz') for k in (*NAMES, 'replay')}
    for block in BLOCKS:
        for split in ('low', 'high'):
            src = root/block/split
            for file in [src/'manifest.json', src/'scan.npz', *sorted(src.glob('full-*.*'))]:
                if file.suffix in ('.json', '.npz'):
                    hashes[file.relative_to(root).as_posix()] = digest(file)
            cases.extend(cohort(src, block, split, folder))
    rows = [dict(layout=j, **action) for j, case in enumerate(cases) for action in case['actions']]
    return dict(layouts=len(cases), no_scored_action=sum(not case['actions'] for case in cases),
                max_log_delta=max((r['max_log_delta'] for r in rows), default=None),
                bootstrap=BOOTSTRAP, seed=SEED, source=source(frozen(folder), folder),
                overall=summary(rows), strata=strata(rows, target=True), mix=mix(rows),
                cases=cases, hashes=hashes)


def audit(root, publish=False):
    file = Path(root)/'scores/transfer.json'
    if publish and file.exists():
        raise FileExistsError(file)
    result = evaluate(root)
    if publish:
        save(file, result)
    else:
        compare(result, read(file), 'transfer')
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    result = audit(args.root, args.publish)
    print(result['layouts'], result['overall']['actions'], result['overall']['layout_weighted'])
