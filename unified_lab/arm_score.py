"""Recreate the V16 robot policies from the scan, overhead RGB-D, goals and weights."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from pose_lab.arm_score import (
    BUDGET, COMMAND_TOL, HZ, _check_decision, _commands, _evidence, _load, _match, _paired,
    _pose_error, _summary,
)
from pose_lab.planner import cases
from .planner import load_models, plan
from .vision import estimate, scan


MODES = ('open', 'closed', 'guarded')
COMPARISONS = (('open', 'closed'), ('open', 'guarded'), ('closed', 'guarded'))


def _scan(path, digest):
    """Read the camera before inspecting any object transforms or trial telemetry."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Initial scan differs from the capture manifest')
    with np.load(path, allow_pickle=False) as z:
        K, T = z['K'], z['T']
        inferred = scan(z['rgb'], z['depth'], K, T)
        if len(inferred) != 3:
            raise ValueError('Expected a scan of three pieces')
        for i, shape in enumerate(inferred):
            if shape.ndim != 2 or shape.shape[1] != 2 or not len(shape) or not np.isfinite(shape).all():
                raise ValueError('Invalid scan geometry')
            np.testing.assert_allclose(shape, z[f'cells_{i}'], atol=1.e-8, rtol=0.)
    return K, T, inferred


def _scan_errors(inferred, layout):
    """Report tile-count and Hausdorff diagnostics only after decision replay."""
    errors = []
    for a, b in zip(inferred, layout):
        d = cdist(a, b)
        errors.append(float(1000*max(d.min(axis=0).max(), d.min(axis=1).max())))
    return dict(inferred_tiles=[len(x) for x in inferred], reference_tiles=[len(x) for x in layout],
                hausdorff_mm=errors)


def _replay(rgb, depth, K, T, goal, mode, models, inferred):
    """Rebuild the action queue without accessing logs or future states."""
    if mode not in MODES:
        raise ValueError(mode)
    observed, decisions, actions, pending = [], [], [], []
    status = 'budget'
    for k in range(BUDGET+1):
        if k >= len(rgb) or k >= len(depth):
            raise ValueError('Missing decision frame')
        pose = estimate(rgb[k], depth[k], K, T, inferred, tabletop=True)
        observed.append(pose)
        if k == BUDGET:
            break
        if k == 0 or mode != 'open':
            if not np.isfinite(pose).all():
                status = 'lost pose'
                break
            options = dict(guarded=True, incumbent=pending) if mode == 'guarded' else {}
            decision = plan(pose.copy(), goal.copy(), BUDGET-k, models, inferred, **options)
            decisions.append(decision)
            pending = list(decision['commands'])
        if not pending:
            status = 'planner stop'
            break
        actions.append(pending.pop(0))
    return np.stack(observed), decisions, _commands(actions), status


def _retention(decisions):
    """Compare the executed action with the next command queued one decision earlier."""
    retained = []
    for old, new in zip(decisions, decisions[1:]):
        if len(old['commands']) >= 2 and len(new['commands']):
            retained.append(_match(_commands(old['commands'])[1], _commands(new['commands'])[0]))
    return dict(incumbent_compared=len(retained), incumbent_retained=sum(retained),
                incumbent_changed=len(retained)-sum(retained))


def _trial(src, split, i, mode, initial, goal, model, K, T, inferred):
    stem = src/f'{mode}-{i:03d}'
    log = _load(stem.with_suffix('.json'))
    if (log['split'], log['case'], log['mode']) != (split, i, mode):
        raise ValueError(f'Wrong recording for {stem.name}')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        z = dict(archive)
    np.testing.assert_array_equal(z['K'], K)
    np.testing.assert_array_equal(z['T'], T)
    np.testing.assert_allclose(z['initial'], initial, atol=1.e-7)
    np.testing.assert_allclose(z['goal'], goal, atol=1.e-7)
    observed, decisions, actions, status = _replay(z['rgb'], z['depth'], K, T, goal, mode, model, inferred)
    if (status != log['status'] or len(z['rgb']) != len(observed) or len(z['depth']) != len(observed)
            or len(decisions) != len(log['plans']) or actions.shape != z['actions'].shape):
        raise ValueError(f'Inconsistent stop or observation count in {stem.name}')
    np.testing.assert_allclose(observed, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    np.testing.assert_allclose(actions, z['actions'], atol=COMMAND_TOL, rtol=0.)
    np.testing.assert_array_equal(z['ticks'][:len(decisions)], log['planner_ticks'])
    for recorded, decision in zip(log['plans'], decisions):
        _check_decision(recorded, decision)

    # Only now read physical outcomes and contact sensors.
    sensors = _evidence(z, log)
    actual = z['state'][z['ticks'], :, :7]
    distance = np.linalg.norm(actual[:, 0, :2]-goal, axis=1)*1000
    errors = _pose_error(observed, actual)
    first_queue = _commands(log['plans'][0]['commands']) if decisions else _commands([])
    initial_changes = sum(not _match(x, y) for x, y in zip(z['actions'][1:], first_queue[1:]))
    for k, sensor in enumerate(sensors):
        queue, index = (0, k) if mode == 'open' else (k, 0)
        prediction = np.asarray(log['plans'][queue]['predicted'][index])
        err = _pose_error(prediction, actual[k+1])
        sensor.update(predicted_target_xyz_mm=float(err[0, 0]), predicted_target_angle_deg=float(err[0, 1]))
    result = dict(distance_mm=distance.tolist(), final_mm=float(distance[-1]), strokes=len(actions),
                  status=status, planner_calls=len(decisions), valid_poses=len(errors),
                  changed_vs_initial=initial_changes, sensors=sensors, **_retention(log['plans']))
    return result, z['actions'], errors


def _mode_summary(rows):
    counts = {k: sum(r[k] for r in rows) for k in ('incumbent_compared', 'incumbent_retained',
                                                   'incumbent_changed')}
    sensors = [s for r in rows for s in r['sensors']]
    means = {k: float(np.mean([s[k] for s in sensors])) if sensors else None
             for k in ('predicted_target_xyz_mm', 'predicted_target_angle_deg')}
    return dict(**_summary(rows), **counts, **means)


def _pair(reference, policy, results, commands):
    a, b = commands[reference], commands[policy]
    return dict(improvement_mm=results[reference]['final_mm']-results[policy]['final_mm'],
                first_matching=_match(a[0], b[0]) if len(a) and len(b) else None,
                compared_after_first=max(0, min(len(a), len(b))-1),
                changed_after_first=sum(not _match(x, y) for x, y in zip(a[1:], b[1:])))


def _comparison(rows):
    gains = np.asarray([row['improvement_mm'] for row in rows])
    return dict(**_paired(rows), wins_over_5mm=int((gains > 5.).sum()),
                losses_over_5mm=int((gains < -5.).sum()),
                worst_regression_mm=float(max(0., -gains.min())))


def evaluate(src, weights_path, split):
    """Retain all layouts, including early planner stops and any lost observations."""
    src, weights_path = Path(src), Path(weights_path)
    meta = _load(src/'manifest.json')
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if digest != meta['model_sha256']:
        raise ValueError('World model differs from the checkpoint used in simulation')
    layouts = list(cases(split))
    names = sorted(f'{mode}-{i:03d}' for i in range(len(layouts)) for mode in MODES)
    if (meta['split'] != split or sorted(meta['modes']) != sorted(MODES)
            or sorted(meta['recordings']) != names or meta['stroke_budget'] != BUDGET
            or meta['hz'] != HZ):
        raise ValueError('Expected complete matched trials for this split')
    model = load_models(weights_path)
    K, T, inferred = _scan(src/'scan.npz', meta['scan_sha256'])
    records, residuals, total = [], [], 0
    for i, (initial, goal) in enumerate(layouts):
        results, commands = {}, {}
        for mode in MODES:
            results[mode], commands[mode], error = _trial(
                src, split, i, mode, initial, goal, model, K, T, inferred)
            residuals.append(error)
            total += 3*(len(commands[mode])+1)
        pairs = {f'{a}_vs_{b}': _pair(a, b, results, commands) for a, b in COMPARISONS}
        records.append(dict(case=i, goal_xy_m=goal.tolist(), **results, paired=pairs))
    errors = np.concatenate(residuals)
    mean = errors.mean(0).tolist() if len(errors) else [None, None]
    peak = errors.max(0).tolist() if len(errors) else [None, None]
    vision = dict(valid=len(errors), total=total, mean_xyz_mm=mean[0], max_xyz_mm=peak[0],
                  mean_angle_deg=mean[1], max_angle_deg=peak[1])
    scores = {m: _mode_summary([r[m] for r in records]) for m in MODES}
    paired = {k: _comparison([r['paired'][k] for r in records]) for k in records[0]['paired']}
    from .shapes import cells
    scan_stats = _scan_errors(inferred, cells('arm'+split))
    return dict(split=split, model_sha256=digest, scan_sha256=meta['scan_sha256'], layouts=len(records),
                stroke_budget=BUDGET, **scores, paired=paired, scan=scan_stats, vision=vision, cases=records)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=('dev', 'test'))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.src, args.weights, args.split), indent=2, allow_nan=False))
