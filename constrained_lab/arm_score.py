"""Audit V20 Franka trials without exposing physical parameters to the controllers."""
from argparse import ArgumentParser
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from object_lab.arm_score import (
    _check_plan as _check_base, _hand_impulses, _mode_summary as _base_summary,
    _physical_readback, _properties,
)
from pose_lab.arm_score import (
    BUDGET, COMMAND_TOL, HZ, _commands, _evidence, _load, _match, _pose_error,
)
from unified_lab.arm_score import _comparison, _pair, _retention, _scan, _scan_errors
from unified_lab.vision import estimate
from .robot import MODES, SPLITS, arm_layout, robot


COMPARISONS = tuple(combinations(MODES, 2))


def _planner(*args):
    from .planner import plan
    return plan(*args)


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
        decision = _planner(pose.copy(), goal.copy(), BUDGET-k, models, inferred, mode, list(history))
        decisions.append(decision)
        if not decision['commands']:
            status = 'planner stop'
            break
        actions.append(np.asarray(decision['commands'][0], dtype=float))
    if len(actions) != len(impulses):
        raise ValueError('Wrong count of stroke observations')
    return np.stack(observed), decisions, _commands(actions), status


def _check_plan(logged, replay):
    _check_base(logged, replay)
    for field in ('retained', 'probe_gain', 'hypotheses'):
        if (field in logged) != (field in replay):
            raise ValueError(f'Missing {field} in a recorded or replayed decision')
        a, b = logged.get(field), replay.get(field)
        if a is None and b is None:
            continue
        if field == 'retained':
            if not isinstance(a, bool) or not isinstance(b, (bool, np.bool_)) or a != b:
                raise ValueError('Inconsistent retention decision')
            continue
        x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Invalid {field}')
        if field == 'probe_gain' and x.ndim != 0:
            raise ValueError('Probe gain must be a scalar')
        if field == 'hypotheses' and (x.ndim != 1 or np.any(x < 0) or np.any(y < 0)):
            raise ValueError('Expected a vector of nonnegative hypothesis weights')
        np.testing.assert_allclose(x, y, rtol=1.e-4, atol=1.e-5)


def _updates(plans, props):
    """Keep V18 first-push fields. A second update requires a third planner call."""
    retained = [p['retained'] for p in plans if p.get('retained') is not None]
    return dict(**_properties(plans, props), after_second=_properties(plans[1:], props),
                retained=sum(retained), retention_checks=len(retained),
                probe_gain=plans[0].get('probe_gain') if plans else None, **_retention(plans))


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
                  changed_vs_initial=initial_changes, sensors=sensors, **_updates(log['plans'], props))
    return result, z['actions'], errors


def _mode_summary(rows):
    result = _base_summary(rows)
    second = [r['after_second'] for r in rows]
    mass = [s['mass_error_kg'] for s in second if s['mass_error_kg'] is not None]
    friction = [s['friction_error'] for s in second if s['friction_error'] is not None]
    result['after_second'] = dict(
        mass_estimates=len(mass), friction_estimates=len(friction),
        mass_mae_kg=float(np.mean(mass)) if mass else None,
        friction_mae=float(np.mean(friction)) if friction else None)
    for key in ('incumbent_compared', 'incumbent_retained', 'incumbent_changed', 'retained', 'retention_checks'):
        result[key] = sum(r[key] for r in rows)
    gains = [r['probe_gain'] for r in rows if r['probe_gain'] is not None]
    result['probe_gain'] = float(np.mean(gains)) if gains else None
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    scores = {m: _mode_summary([r[m] for r in records]) for m in MODES}
    paired = {k: _comparison([r['paired'][k] for r in records]) for k in records[0]['paired']}
    return dict(split=split, model_sha256=digest, scan_sha256=scan_sha, layouts=len(records),
                stroke_budget=BUDGET, **scores, paired=paired, scan=scan_stats, vision=vision, cases=records)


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
    from .planner import load_models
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
        records.append(dict(case=i, split=split, source_case=i, goal_xy_m=goal.tolist(),
                            target_mass_kg=float(props[0, 0]),
                            target_friction=float(props[0, 1]), **results, paired=pairs))
    errors = np.concatenate(residuals)
    mean = errors.mean(0).tolist() if len(errors) else [None, None]
    peak = errors.max(0).tolist() if len(errors) else [None, None]
    vision = dict(valid=len(errors), total=total, mean_xyz_mm=mean[0], max_xyz_mm=peak[0],
                  mean_angle_deg=mean[1], max_angle_deg=peak[1])
    return _summarize(split, digest, meta['scan_sha256'], _scan_errors(inferred, arm_layout(split)),
                      records, vision)


def _combine(cohorts):
    """Pool trials and bootstrap their paired differences. Keep the two cohorts separately."""
    records = []
    for key in ('low', 'high'):
        group = cohorts[key]
        if group['split'] != key or len(group['cases']) != SPLITS[key][1]:
            raise ValueError('Missing cohort or incomplete paired layouts')
        for row in group['cases']:
            records.append(dict(row, split=key, source_case=row['case'], case=len(records)))
    digest = cohorts['low']['model_sha256']
    if digest != cohorts['high']['model_sha256']:
        raise ValueError('Expected the same weights for both test cohorts')
    vision = {k: sum(c['vision'][k] for c in cohorts.values()) for k in ('valid', 'total')}
    valid = [c['vision'] for c in cohorts.values() if c['vision']['valid']]
    for suffix in ('xyz_mm', 'angle_deg'):
        mean, peak = 'mean_'+suffix, 'max_'+suffix
        vision[mean] = sum(v[mean]*v['valid'] for v in valid)/vision['valid'] if valid else None
        vision[peak] = max((v[peak] for v in valid), default=None)
    scans = {key: c['scan'] for key, c in cohorts.items()}
    sha = {key: c['scan_sha256'] for key, c in cohorts.items()}
    pooled = _summarize('both', digest, sha, scans, records, vision)
    pooled['cohorts'] = {key: {k: v for k, v in c.items() if k != 'cases'} for key, c in cohorts.items()}
    return pooled


def evaluate_both(root, weights_path):
    return _combine({s: evaluate(Path(root)/s, weights_path, s) for s in ('low', 'high')})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    args = parser.parse_args()
    data = (evaluate_both(args.src, args.weights) if args.split == 'both'
            else evaluate(args.src, args.weights, args.split))
    print(json.dumps(data, indent=2, allow_nan=False))
