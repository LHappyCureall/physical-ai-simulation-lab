"""Reconstruct V17/V18 decisions from RGB-D, commands and aggregate hand impulses."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

from pose_lab.arm_score import (
    BUDGET, COMMAND_TOL, HZ, _check_decision, _commands, _evidence, _load, _match,
    _pose_error, _summary,
)
from unified_lab.arm_score import _comparison, _pair, _scan, _scan_errors
from unified_lab.vision import estimate
from .planner import load_models, plan
from .protocol import arm_layout, robot


MODES = ('blind', 'fixed', 'active', 'risk')
COMPARISONS = (('blind', 'fixed'), ('blind', 'active'), ('blind', 'risk'),
               ('fixed', 'active'), ('active', 'risk'))


def _hand_impulses(ticks, paddle):
    """Return one contact impulse per completed stroke, without object identities."""
    if (ticks.ndim != 1 or not len(ticks) or ticks[0] != 0 or ticks[-1] != len(paddle)
            or (np.diff(ticks) <= 0).any() or paddle.shape != (len(paddle), 3)
            or not np.isfinite(paddle).all() or (paddle < 0).any()):
        raise ValueError('Malformed hand impulse history')
    return [float(paddle[a:b].sum(dtype=np.float64)) for a, b in zip(ticks[:-1], ticks[1:])]


def _replay(rgb, depth, K, T, goal, mode, models, inferred, impulses):
    """A planner receives no future pixels, contact labels, hidden properties or simulator poses."""
    if mode not in MODES:
        raise ValueError(mode)
    observed, decisions, actions, history = [], [], [], []
    status = 'budget'
    for k in range(BUDGET+1):
        if k >= len(rgb) or k >= len(depth):
            raise ValueError('Missing decision frame')
        pose = estimate(rgb[k], depth[k], K, T, inferred, tabletop=True)
        if k:
            if k > len(impulses):
                raise ValueError('Missing hand impulse for an applied command')
            history.append((observed[-1].copy(), actions[-1].copy(), pose.copy(), impulses[k-1]))
        observed.append(pose)
        if k == BUDGET:
            break
        if not np.isfinite(pose).all():
            status = 'lost pose'
            break
        decision = plan(pose.copy(), goal.copy(), BUDGET-k, models, inferred, mode, list(history))
        decisions.append(decision)
        if not decision['commands']:
            status = 'planner stop'
            break
        actions.append(np.asarray(decision['commands'][0], dtype=float))
    if len(actions) != len(impulses):
        raise ValueError('Wrong count of stroke observations')
    return np.stack(observed), decisions, _commands(actions), status


def _check_plan(logged, replay):
    _check_decision(logged, replay)
    for name in ('estimated_mass', 'estimated_friction', 'sigma_mm'):
        x, y = logged.get(name), replay.get(name)
        if x is None and y is None:
            continue
        if (x is None or y is None or not np.isfinite(x) or not np.isfinite(y)
                or (name == 'sigma_mm' and min(x, y) < 0)):
            raise ValueError(f'Invalid {name}')
        np.testing.assert_allclose(x, y, rtol=1.e-4, atol=1.e-3 if name == 'sigma_mm' else 1.e-5)


def _physical_readback(meta, logged, props):
    nominal = np.asarray(meta['base_mass_kg'])
    inertia = np.asarray(meta['base_inertia_kg_m2'])
    if (nominal.shape != (3,) or np.any(nominal <= 0) or inertia.shape not in ((3, 9), (3, 3, 3))
            or not np.isfinite(inertia).all() or not np.isfinite(nominal).all()
            or (np.linalg.norm(inertia.reshape(3, 9), axis=1) <= 0).any()):
        raise ValueError('Invalid nominal mass or inertia')
    ratio = (props[:, 0]/nominal).reshape((3,)+(1,)*(inertia.ndim-1))
    np.testing.assert_allclose(logged['inertias_kg_m2'], inertia*ratio, rtol=1.e-4, atol=1.e-9)
    np.testing.assert_allclose(logged['masses_kg'], props[:, 0], rtol=1.e-5)
    np.testing.assert_allclose(logged['friction'], props[:, 1], atol=1.e-7)


def _properties(plans, props):
    """Estimate the target once, immediately after the first stroke."""
    decision = plans[1] if len(plans) > 1 else {}
    mass = decision.get('estimated_mass')
    friction = decision.get('estimated_friction')
    return dict(estimated_mass=mass, estimated_friction=friction,
                mass_error_kg=None if mass is None else float(abs(mass-props[0, 0])),
                friction_error=None if friction is None else float(abs(friction-props[0, 1])))


def _trial(src, split, i, mode, initial, goal, model, K, T, inferred, props, meta):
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
    impulses = _hand_impulses(z['ticks'], z['paddle'])
    np.testing.assert_allclose(impulses, log['hand_impulse_Ns'], atol=1.e-9, rtol=0.)
    observed, decisions, actions, status = _replay(
        z['rgb'], z['depth'], K, T, goal, mode, model, inferred, impulses)
    if (status != log['status'] or len(z['rgb']) != len(observed) or len(z['depth']) != len(observed)
            or len(decisions) != len(log['plans']) or actions.shape != z['actions'].shape):
        raise ValueError(f'Inconsistent stop or observation count in {stem.name}')
    np.testing.assert_allclose(observed, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    np.testing.assert_allclose(actions, z['actions'], atol=COMMAND_TOL, rtol=0.)
    np.testing.assert_array_equal(z['ticks'][:len(decisions)], log['planner_ticks'])
    for recorded, decision in zip(log['plans'], decisions):
        _check_plan(recorded, decision)

    # Only now use hidden physical properties, simulator poses and object-level sensor data.
    _physical_readback(meta, log['properties'], props)
    sensors = _evidence(z, log)
    actual = z['state'][z['ticks'], :, :7]
    distance = np.linalg.norm(actual[:, 0, :2]-goal, axis=1)*1000
    errors = _pose_error(observed, actual)
    first_queue = _commands(log['plans'][0]['commands']) if decisions else _commands([])
    initial_changes = sum(not _match(x, y) for x, y in zip(z['actions'][1:], first_queue[1:]))
    for k, sensor in enumerate(sensors):
        decision = log['plans'][k]
        prediction = np.asarray(decision['predicted'][0])
        err = _pose_error(prediction, actual[k+1])
        xy = float(1000*np.linalg.norm(prediction[0, :2]-actual[k+1, 0, :2]))
        sensor.update(predicted_target_xyz_mm=float(err[0, 0]), predicted_target_angle_deg=float(err[0, 1]),
                      predicted_target_xy_mm=xy, sigma_mm=decision.get('sigma_mm'))
    result = dict(distance_mm=distance.tolist(), final_mm=float(distance[-1]), strokes=len(actions),
                  status=status, planner_calls=len(decisions), valid_poses=len(errors),
                  changed_vs_initial=initial_changes, sensors=sensors, **_properties(log['plans'], props))
    return result, z['actions'], errors


def _calibration(sensors):
    """Compare predicted radial XY RMS with measured radial XY RMS, pooled over strokes."""
    valid = [s for s in sensors if s.get('sigma_mm') is not None]
    if not valid:
        return dict(strokes=0)
    actual = np.array([s['predicted_target_xy_mm'] for s in valid])
    sigma = np.array([s['sigma_mm'] for s in valid])
    predicted = float(np.sqrt(np.mean(sigma**2)))
    measured = float(np.sqrt(np.mean(actual**2)))
    return dict(strokes=len(valid), predicted_rms_mm=predicted, observed_rms_mm=measured,
                rms_gap_mm=measured-predicted, within_sigma=int((actual <= sigma).sum()),
                within_two_sigma=int((actual <= 2*sigma).sum()))


def _mode_summary(rows):
    sensors = [s for r in rows for s in r['sensors']]
    probes = [r['sensors'][0] for r in rows if r['sensors']]
    moves = [s for r in rows for s in r['sensors'][1:]]
    means = {k: float(np.mean([s[k] for s in sensors])) if sensors else None
             for k in ('predicted_target_xyz_mm', 'predicted_target_angle_deg', 'predicted_target_xy_mm')}
    mass = [r['mass_error_kg'] for r in rows if r['mass_error_kg'] is not None]
    friction = [r['friction_error'] for r in rows if r['friction_error'] is not None]
    return dict(**_summary(rows), **means, mass_estimates=len(mass), friction_estimates=len(friction),
                mass_mae_kg=float(np.mean(mass)) if mass else None,
                friction_mae=float(np.mean(friction)) if friction else None,
                first_strokes=len(probes), subsequent_strokes=len(moves),
                first_hand_Ns=float(sum(s['paddle_Ns'] for s in probes)),
                first_with_target=sum(s['target_Ns'] > 1.e-7 for s in probes),
                calibration=_calibration(sensors), after_probe_calibration=_calibration(moves))


def evaluate(src, weights_path, split):
    """Retain all layouts, including early planner stops and any lost observations."""
    src, weights_path = Path(src), Path(weights_path)
    meta = _load(src/'manifest.json')
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if digest != meta['model_sha256']:
        raise ValueError('World model differs from the checkpoint used in simulation')
    layouts = list(robot(split))
    names = sorted(f'{mode}-{i:03d}' for i in range(len(layouts)) for mode in MODES)
    if (meta['split'] != split or sorted(meta['modes']) != sorted(MODES)
            or sorted(meta['recordings']) != names or meta['stroke_budget'] != BUDGET
            or meta['hz'] != HZ):
        raise ValueError('Expected complete matched trials for this split')
    np.testing.assert_allclose(meta['base_mass_kg'], np.asarray(layouts[0][2])[:, 0], rtol=1.e-5)
    model = load_models(weights_path)
    K, T, inferred = _scan(src/'scan.npz', meta['scan_sha256'])
    records, residuals, total = [], [], 0
    for i, (initial, goal, props) in enumerate(layouts):
        results, commands = {}, {}
        initial, goal, props = map(np.asarray, (initial, goal, props))
        np.testing.assert_allclose(props[:, 1], np.asarray(layouts[0][2])[:, 1], rtol=0., atol=1.e-7)
        for mode in MODES:
            results[mode], commands[mode], error = _trial(
                src, split, i, mode, initial, goal, model, K, T, inferred, props, meta)
            residuals.append(error)
            total += 3*(len(commands[mode])+1)
        pairs = {f'{a}_vs_{b}': _pair(a, b, results, commands) for a, b in COMPARISONS}
        records.append(dict(case=i, goal_xy_m=goal.tolist(), target_mass_kg=float(props[0, 0]),
                            target_friction=float(props[0, 1]), **results, paired=pairs))
    errors = np.concatenate(residuals)
    mean = errors.mean(0).tolist() if len(errors) else [None, None]
    peak = errors.max(0).tolist() if len(errors) else [None, None]
    vision = dict(valid=len(errors), total=total, mean_xyz_mm=mean[0], max_xyz_mm=peak[0],
                  mean_angle_deg=mean[1], max_angle_deg=peak[1])
    scores = {m: _mode_summary([r[m] for r in records]) for m in MODES}
    paired = {k: _comparison([r['paired'][k] for r in records]) for k in records[0]['paired']}
    scan_stats = _scan_errors(inferred, arm_layout(split))
    return dict(split=split, model_sha256=digest, scan_sha256=meta['scan_sha256'], layouts=len(records),
                stroke_budget=BUDGET, **scores, paired=paired, scan=scan_stats, vision=vision, cases=records)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=('dev', 'test'))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.src, args.weights, args.split), indent=2, allow_nan=False))
