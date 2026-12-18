"""Audit V22 Franka trials without exposing physical parameters to the controllers."""
from argparse import ArgumentParser
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from constrained_lab.arm_score import _check_plan, _mode_summary as _base_summary, _updates
from object_lab.arm_score import _hand_impulses, _physical_readback
from pose_lab.arm_score import (
    BOOTSTRAP, BUDGET, COMMAND_TOL, HZ, SEED, _commands, _evidence, _load, _match, _pose_error,
)
from unified_lab.arm_score import _comparison, _pair, _scan, _scan_errors
from unified_lab.vision import estimate
from .robot import MODES, SPLITS, V20_WEIGHTS, arm_layout, robot


COMPARISONS = tuple(combinations(MODES, 2))


def _planner(*args):
    from .planner import plan
    return plan(*args)


def _replay(rgb, depth, K, T, goal, mode, models, inferred, impulses, *, modes=MODES, planner=None):
    """A planner receives no future pixels, contact labels, hidden properties or simulator poses."""
    if planner is None:
        planner = _planner
    if mode not in modes:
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
        decision = planner(pose.copy(), goal.copy(), BUDGET-k, models, inferred, mode, list(history))
        decisions.append(decision)
        if not decision['commands']:
            status = 'planner stop'
            break
        actions.append(np.asarray(decision['commands'][0], dtype=float))
    if len(actions) != len(impulses):
        raise ValueError('Wrong count of stroke observations')
    return np.stack(observed), decisions, _commands(actions), status


def _contact(state, impulses):
    """Describe the first measured target-neighbor impact in this stroke.

    The simulator exposes impulse magnitudes, not contact normals. Use the
    angle of the incoming relative COM velocity to the line of centers as a
    glancing proxy. Count only approaching pairs moving at least 10 mm/s.
    """
    target = impulses[:, 0, 1:]
    hit = np.flatnonzero(target.max(axis=1) > 1.e-7)
    angle = None
    if len(hit):
        t = hit[0]
        other = 1+target[t].argmax()
        axis = state[t, other, :2]-state[t, 0, :2]
        velocity = state[t, 0, 7:9]-state[t, other, 7:9]
        speed = np.linalg.norm(velocity)
        closing = velocity @ axis
        if speed >= .010 and closing > 0.:
            cosine = closing / (speed*np.linalg.norm(axis))
            angle = float(np.rad2deg(np.arccos(np.clip(cosine, 0., 1.))))
    return dict(target_pair_Ns=float(target.sum()), pair_contact=bool(len(hit)),
                incidence_deg=angle, glancing=angle is not None and angle >= 30.)


def _turn(before, after):
    return float(_pose_error(before[None], after[None])[0, 1])


def _stroke(sensor, decision, z, k):
    lo, hi = z['ticks'][k:k+2]
    prior, end = z['state'][[lo, hi], 0, :7]
    prediction = np.asarray(decision['predicted'][0][0])
    if prediction.shape != (7,) or not np.isfinite(prediction).all():
        raise ValueError('Invalid target pose forecast')
    err = _pose_error(prediction[None], end[None])[0]
    sensor.update(
        push=k+1, predicted_target_xyz_mm=float(err[0]), predicted_target_angle_deg=float(err[1]),
        predicted_target_xy_mm=float(1000*np.linalg.norm(prediction[:2]-end[:2])),
        predicted_target_pose=prediction.tolist(), measured_target_pose=end.tolist(),
        predicted_turn_deg=_turn(prior, prediction), measured_turn_deg=_turn(prior, end),
        sigma_mm=decision.get('sigma_mm'), **_contact(z['state'][lo:hi], z['contact'][lo:hi]))


def _trial(src, split, i, mode, initial, goal, model, K, T, inferred, props, meta, *,
           replay=_replay, check_plan=_check_plan, stroke=_stroke):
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
    observed, decisions, actions, status = replay(
        z['rgb'], z['depth'], K, T, goal, mode, model, inferred, impulses)
    if (status != log['status'] or len(z['rgb']) != len(observed) or len(z['depth']) != len(observed)
            or len(decisions) != len(log['plans']) or actions.shape != z['actions'].shape):
        raise ValueError(f'Inconsistent stop or observation count in {stem.name}')
    np.testing.assert_allclose(observed, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    np.testing.assert_allclose(actions, z['actions'], atol=COMMAND_TOL, rtol=0.)
    np.testing.assert_array_equal(z['ticks'][:len(decisions)], log['planner_ticks'])
    for recorded, decision in zip(log['plans'], decisions):
        check_plan(recorded, decision)

    # Only now use hidden physical properties, simulator poses and object-level sensor data.
    _physical_readback(meta, log['properties'], props)
    sensors = _evidence(z, log)
    actual = z['state'][z['ticks'], :, :7]
    distance = np.linalg.norm(actual[:, 0, :2]-goal, axis=1)*1000
    errors = _pose_error(observed, actual)
    first_queue = _commands(log['plans'][0]['commands']) if decisions else _commands([])
    initial_changes = sum(not _match(x, y) for x, y in zip(z['actions'][1:], first_queue[1:]))
    for k, sensor in enumerate(sensors):
        stroke(sensor, log['plans'][k], z, k)
    angles = [_turn(actual[0, 0], pose) for pose in actual[:, 0]]
    result = dict(distance_mm=distance.tolist(), final_mm=float(distance[-1]), strokes=len(actions),
                  status=status, planner_calls=len(decisions), valid_poses=len(errors),
                  angle_deg=angles, final_angle_deg=angles[-1],
                  total_turn_deg=sum(s['measured_turn_deg'] for s in sensors),
                  changed_vs_initial=initial_changes, sensors=sensors, **_updates(log['plans'], props))
    return result, z['actions'], errors


def _errors(strokes):
    means = {k: float(np.mean([s[k] for s in strokes])) if strokes else None for k in
             ('predicted_target_angle_deg', 'predicted_target_xyz_mm', 'measured_turn_deg')}
    return dict(strokes=len(strokes), **means)


def _mode_summary(rows):
    result = _base_summary(rows)
    strokes = [s for r in rows for s in r['sensors']]
    pairs = [s for s in strokes if s['pair_contact']]
    repeated = [s for r in rows for previous, s in zip(r['sensors'], r['sensors'][1:])
                if previous['pair_contact'] and s['pair_contact']]
    result.update(
        mean_final_angle_deg=float(np.mean([r['final_angle_deg'] for r in rows])),
        mean_total_turn_deg=float(np.mean([r['total_turn_deg'] for r in rows])),
        by_push=[_errors([s for s in strokes if s['push'] == k+1]) for k in range(BUDGET)],
        pair_contact=_errors(pairs), consecutive_contact=_errors(repeated),
        glancing=_errors([s for s in pairs if s['glancing']]),
        incidence_measured=sum(s['incidence_deg'] is not None for s in pairs))
    return result


def _contrast(records, a, b):
    """Pair by initial layout. Controllers may select different actions and stop early.

    For forecasts, average errors over the common prefix of executed push numbers
    before bootstrapping layouts. A positive difference means the second mode
    had the smaller error or, for the final angle, less orientation change.
    """
    def interval(values):
        if not values:
            return dict(layouts=0, mean=None, ci95=None)
        rng = np.random.default_rng(SEED)
        draws = rng.choice(values, size=(BOOTSTRAP, len(values)), replace=True).mean(1)
        return dict(layouts=len(values), mean=float(np.mean(values)),
                    ci95=np.percentile(draws, [2.5, 97.5]).tolist())

    result = _comparison([r['paired'][f'{a}_vs_{b}'] for r in records])
    result['final_angle_delta_deg'] = interval([r[a]['final_angle_deg']-r[b]['final_angle_deg']
                                               for r in records])
    pairs = [list(zip(r[a]['sensors'], r[b]['sensors'])) for r in records]
    result['common_strokes'] = sum(map(len, pairs))
    for key, unit in [('angle', 'deg'), ('xyz', 'mm')]:
        metric = f'predicted_target_{key}_{unit}'
        result[f'forecast_{key}_delta_{unit}'] = interval(
            [np.mean([s[metric]-t[metric] for s, t in common]) for common in pairs if common])
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision, *, modes=MODES, summary=_mode_summary):
    scores = {m: summary([r[m] for r in records]) for m in modes}
    paired = {f'{a}_vs_{b}': _contrast(records, a, b) for a, b in combinations(modes, 2)}
    return dict(split=split, model_sha256=digest, scan_sha256=scan_sha, layouts=len(records),
                stroke_budget=BUDGET, **scores, paired=paired, scan=scan_stats, vision=vision, cases=records)


def evaluate(src, weights_path, split, *, modes=MODES, layout_source=robot, shapes=arm_layout,
             baseline=V20_WEIGHTS, digest_key='v20_sha256', load_models=None,
             trial=_trial, summarize=_summarize):
    """Retain all layouts, including early planner stops and any lost observations."""
    src, weights_path = Path(src), Path(weights_path)
    meta = _load(src/'manifest.json')
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if digest != meta['model_sha256']:
        raise ValueError('World model differs from the checkpoint used in simulation')
    prior_sha = hashlib.sha256(baseline.read_bytes()).hexdigest()
    if meta[digest_key] != prior_sha:
        raise ValueError('The reference model differs from its recorded checkpoint')
    layouts = list(layout_source(split))
    names = sorted(f'{mode}-{i:03d}' for i in range(len(layouts)) for mode in modes)
    if (meta['split'] != split or sorted(meta['modes']) != sorted(modes)
            or sorted(meta['recordings']) != names or meta['stroke_budget'] != BUDGET
            or meta['hz'] != HZ):
        raise ValueError('Expected complete matched trials for this split')
    np.testing.assert_allclose(meta['base_mass_kg'], np.asarray(layouts[0][2])[:, 0], rtol=1.e-5)
    if load_models is None:
        from .planner import load_models
    model = load_models(weights_path)
    K, T, inferred = _scan(src/'scan.npz', meta['scan_sha256'])
    records, residuals, total = [], [], 0
    for i, (initial, goal, props) in enumerate(layouts):
        results, commands = {}, {}
        initial, goal, props = map(np.asarray, (initial, goal, props))
        np.testing.assert_allclose(props[:, 1], np.asarray(layouts[0][2])[:, 1], rtol=0., atol=1.e-7)
        for mode in modes:
            results[mode], commands[mode], error = trial(
                src, split, i, mode, initial, goal, model, K, T, inferred, props, meta)
            residuals.append(error)
            total += 3*(len(commands[mode])+1)
        pairs = {f'{a}_vs_{b}': _pair(a, b, results, commands) for a, b in combinations(modes, 2)}
        records.append(dict(case=i, split=split, source_case=i, goal_xy_m=goal.tolist(),
                            target_mass_kg=float(props[0, 0]),
                            target_friction=float(props[0, 1]), **results, paired=pairs))
    errors = np.concatenate(residuals)
    mean = errors.mean(0).tolist() if len(errors) else [None, None]
    peak = errors.max(0).tolist() if len(errors) else [None, None]
    vision = dict(valid=len(errors), total=total, mean_xyz_mm=mean[0], max_xyz_mm=peak[0],
                  mean_angle_deg=mean[1], max_angle_deg=peak[1])
    result = summarize(split, digest, meta['scan_sha256'], _scan_errors(inferred, shapes(split)),
                       records, vision)
    result[digest_key] = prior_sha
    return result


def _combine(cohorts, *, summarize=_summarize, digest_key='v20_sha256', splits=SPLITS):
    """Pool trials and bootstrap their paired differences. Keep the two cohorts separately."""
    records = []
    for key in ('low', 'high'):
        group = cohorts[key]
        if group['split'] != key or len(group['cases']) != splits[key][1]:
            raise ValueError('Missing cohort or incomplete paired layouts')
        for row in group['cases']:
            records.append(dict(row, split=key, source_case=row['case'], case=len(records)))
    digest = cohorts['low']['model_sha256']
    if (digest != cohorts['high']['model_sha256']
            or cohorts['low'][digest_key] != cohorts['high'][digest_key]):
        raise ValueError('Expected the same weights for both test cohorts')
    vision = {k: sum(c['vision'][k] for c in cohorts.values()) for k in ('valid', 'total')}
    valid = [c['vision'] for c in cohorts.values() if c['vision']['valid']]
    for suffix in ('xyz_mm', 'angle_deg'):
        mean, peak = 'mean_'+suffix, 'max_'+suffix
        vision[mean] = sum(v[mean]*v['valid'] for v in valid)/vision['valid'] if valid else None
        vision[peak] = max((v[peak] for v in valid), default=None)
    scans = {key: c['scan'] for key, c in cohorts.items()}
    sha = {key: c['scan_sha256'] for key, c in cohorts.items()}
    pooled = summarize('both', digest, sha, scans, records, vision)
    pooled[digest_key] = cohorts['low'][digest_key]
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
