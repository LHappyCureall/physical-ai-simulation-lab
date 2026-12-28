"""Audit V42 Franka. Only the two-policy paired block determines the targets."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from horizon_lab import score as previous
from horizon_lab.robot import protocol as prior_protocol
from object_lab.arm_score import _hand_impulses, _physical_readback
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import HZ, BOOTSTRAP, SEED, _evidence, _pose_error
from pose_lab.audit import compare, read
from reach_lab.robot import references
from sequence_lab.score import _check_log, _measure_move
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from .robot import BLOCKS, BUDGET, MODEL, PRIOR, EVENT, UNIFORM, protocol
from .score_metrics import indices, latency_interval, outcome, paired, step_error, timing


def _servo(z, mode, plans, scan, *, select_servo=None):
    """Verify cadence against measured push phases, then register every saved frame."""
    ticks, owners = [], []
    for k, cmd in enumerate(z['actions']):
        if select_servo is not None:
            policy = select_servo(mode, k, plans[k])
            if policy is None:
                continue
            start = int(z['ticks'][k])
            phases = z['phase'][start:z['ticks'][k+1]]
            guarded = getattr(policy, 'include_lift', False)
            push = np.flatnonzero(np.isin(phases, (2, 3)) if guarded else phases == 2)
            if guarded and (len(push) != round(HZ*(cmd[4]+.16))
                            or np.any(np.diff(push) != 1)
                            or not np.all(phases[push[:int(HZ*cmd[4])]] == 2)
                            or not np.all(phases[push[int(HZ*cmd[4]):]] == 3)):
                raise ValueError('Expected a continuous push and lift')
            for offset in policy.schedule(cmd):
                ticks.append(start+int(push[offset]))
                owners.append(k)
        elif k and mode not in ('blind', 'v38') and plans[k]['horizon']['body'] == 0:
            start = int(z['ticks'][k])
            push = np.flatnonzero(z['phase'][start:z['ticks'][k+1]] == 2)
            for tick in push[48::16]:
                ticks.append(start+int(tick))
                owners.append(k)
    n = len(ticks)
    if n and not np.issubdtype(z['servo_ticks'].dtype, np.integer):
        raise ValueError('Noninteger servo timestamps')
    np.testing.assert_array_equal(z['servo_ticks'], ticks)
    shapes = dict(servo_rgb=z['rgb'].shape[1:], servo_depth=z['depth'].shape[1:],
                  servo_pose=(3, 7), servo_ms=(), servo_delta=(2,))
    for key, shape in shapes.items():
        if z[key].shape != (n, *shape) and not (n == 0 and z[key].shape == (0,)):
            raise ValueError(f'Misaligned {key}')
    if not n:
        return []
    ms, delta = z['servo_ms'], z['servo_delta']
    norm = np.linalg.norm(delta, axis=1)
    if (not np.isfinite(norm).all() or np.any(norm > .01000001)
            or not np.isfinite(ms).all() or np.any(ms <= 0.)):
        raise ValueError('Invalid servo time or endpoint correction')
    poses = np.stack([estimate(rgb, d, *scan, tabletop=True)
                      for rgb, d in zip(z['servo_rgb'], z['servo_depth'])])
    np.testing.assert_allclose(poses, z['servo_pose'], atol=1.e-6, rtol=0., equal_nan=True)
    valid = np.isfinite(poses).all(axis=2)
    results = []
    for i, (k, t) in enumerate(zip(owners, ticks)):
        error = _pose_error(poses[i, :1], z['state'][t, :1, :7])
        results.append(dict(stroke=k, tick=t, ms=float(ms[i]), correction_mm=float(1000*norm[i]),
                            valid_poses=int(valid[i].sum()),
                            target_xyz_mm=float(error[0, 0]) if len(error) else None,
                            target_deg=float(error[0, 1]) if len(error) else None))
    return results


def _trial(src, meta, i, mode, layout, scan, *, select_servo=None, shared=False):
    stem = src/f'{mode}-{i:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['mode'], log['case'], log['split']) != (mode, i, meta['split']):
        raise ValueError(f'Incorrect trial identity in {stem.name}')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        z = dict(archive)
    _check_log(z, log, BUDGET)
    initial, goal, props = map(np.asarray, layout)
    np.testing.assert_allclose(z['initial'], initial, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(z['goal'], goal, atol=1.e-7, rtol=0.)
    K, T, inferred = scan
    np.testing.assert_array_equal(z['K'], K)
    np.testing.assert_array_equal(z['T'], T)
    n = len(z['actions'])
    if len(z['rgb']) != n+1 or z['rgb'].shape != (*z['depth'].shape, 3):
        raise ValueError('Incomplete RGB-D history')
    poses = np.stack([estimate(rgb, d, K, T, inferred, tabletop=True)
                      for rgb, d in zip(z['rgb'], z['depth'])])
    np.testing.assert_allclose(poses, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    sensors = _evidence(z, log)
    _physical_readback(meta, log['properties'], props)
    state, ticks = z['state'], z['ticks']
    np.testing.assert_allclose(_hand_impulses(ticks, z['paddle']), log['hand_impulse_Ns'],
                               atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(state[..., 3:7], axis=-1), 1., atol=1.e-5)
    if (_pose_error(state[0, :, :7], initial) > [1., 1.]).any():
        raise ValueError('Measured reset differs from schedule by over 1 mm or 1 degree')
    errors = _pose_error(poses, state[ticks, :, :7])
    physical, strokes, transverse = outcome(z)
    servo = _servo(z, mode, log['plans'], scan, select_servo=select_servo)
    for sensor, row in zip(sensors, strokes):
        row['paddle_Ns'] = sensor['paddle_Ns']
    searches = []
    for k, plan in enumerate(log['plans'][1:], 1):
        item = previous._decision(plan, mode, BUDGET-k, poses[k], inferred, shared=shared)
        if item is None:
            continue
        stage = 'v38' if mode == 'v38' else plan['horizon']['stage']
        if mode != 'v38' and stage not in ('align', 'finish'):
            raise ValueError('Unrecognized planning stage')
        count = 0 if mode == 'v38' else plan['horizon']['counterfactuals']
        if (type(count) is not int or count < 0 or
                (count and (mode == 'coarse' or stage != 'finish' or
                            count > plan['horizon']['levels'][0]['proposed']))):
            raise ValueError('Invalid count of extra terminal candidates')
        item.update(stage=stage, stroke=k, counterfactuals=count)
        searches.append(item)
        if k < n:
            predicted = np.asarray(plan['predicted'])
            if predicted.shape != (item['queue_length'], 3, 7) or not np.isfinite(predicted).all():
                raise ValueError('Missing aligned post-probe forecasts')
            row = strokes[k]
            item.update(**step_error(predicted[0], state[ticks[k+1]], transverse),
                        measured_peak_mm=row['peak_mm'], pair_contact=row['pair_contact'],
                        consecutive=row['pair_contact'] and strokes[k-1]['pair_contact'],
                        measured_hit=row['miss_mm'] <= 10.,
                        measured_pass=row['miss_mm'] <= 10. and row['cumulative_peak_mm'] <= 20.)
            if item['body']:
                item['move'] = _measure_move(z, k, item['body'])
    stop = log['plans'][-1]['reason'] if log['status'] == 'planner stop' else None
    return dict(**physical, status=log['status'], stop_reason=stop, strokes=strokes,
                searches=searches, servo=servo, planning_ms=[p['planning_ms'] for p in log['plans']],
                valid_poses=len(errors), expected_poses=3*(n+1),
                mean_pose_xyz_mm=float(errors[:, 0].mean()) if len(errors) else None,
                mean_pose_deg=float(errors[:, 1].mean()) if len(errors) else None)


def _mean(rows, field):
    return float(np.mean([r[field] for r in rows])) if rows else None


def _servo_summary(rows):
    frames = [f for r in rows for f in r['servo']]
    found = [f for f in frames if f['target_deg'] is not None]
    return dict(frames=len(frames), target_poses=len(found), nominal_hz=HZ//16,
                updates_over_period=sum(f['ms'] > 1000*16/HZ for f in frames),
                valid_poses=sum(f['valid_poses'] for f in frames), expected_poses=len(frames)*3,
                sampled_strokes=sum(len({f['stroke'] for f in r['servo']}) for r in rows),
                changed_strokes=sum(len({f['stroke'] for f in r['servo'] if f['correction_mm'] > 1.e-6})
                                    for r in rows),
                mean_target_xyz_mm=_mean(found, 'target_xyz_mm'), mean_target_deg=_mean(found, 'target_deg'),
                max_correction_mm=max((f['correction_mm'] for f in frames), default=None),
                registration_and_feedback=timing([f['ms'] for f in frames]))


def _summary(rows, index):
    # Reuse V40 physical and solver summaries. Search timing excludes cheap early
    # returns and includes all rejections that actually performed a search.
    result = previous._summary(rows)
    searches = [s for r in rows for s in r['searches']]
    applied = [s for s in searches if s['queue_length']]
    result.update(search=timing([s['planning_ms'] for s in searches]),
                  post_probe=timing([t for r in rows for t in r['planning_ms'][1:]]),
                  all_calls=timing([t for r in rows for t in r['planning_ms']]),
                  servo=_servo_summary(rows), mean_abs_transverse_mm=_mean(rows, 'abs_transverse_mm'),
                  mean_abs_longitudinal_mm=_mean(rows, 'abs_longitudinal_mm'),
                  left_goal=sum(r['left_goal'] for r in rows),
                  near_misses=sum(r['near_miss'] for r in rows))
    result['search']['p95_ci95_ms'] = latency_interval(rows, index)
    failed_goal = result['trials']-result['within_10_mm']
    only_drift = result['within_10_mm']-result['successes']
    both = result['breaches']-only_drift
    result['failures'] = dict(goal_only=failed_goal-both, drift_only=only_drift, both=both)
    for key, subset in (('forecast', applied), ('on_contact', [s for s in applied if s['pair_contact']]),
                        ('consecutive', [s for s in applied if s['consecutive']])):
        result[key].update({k: _mean(subset, k) for k in ('target_yaw_deg', 'neighbor_yaw_deg',
                                                         'transverse_error_mm')})
    result['stages'] = {}
    for label in sorted({s['stage'] for s in searches}):
        group = [s for s in searches if s['stage'] == label]
        result['stages'][label] = dict(search=timing([s['planning_ms'] for s in group]),
                                      applied=sum(bool(s['queue_length']) for s in group),
                                      counterfactuals=sum(s['counterfactuals'] for s in group),
                                      hits=sum(s.get('measured_hit', False) for s in group),
                                      passes=sum(s.get('measured_pass', False) for s in group))
    return result


def _study(cases, modes):
    index = indices(cases)
    return dict(layouts=len(cases), **{m: _summary([r[m] for r in cases], index) for m in modes},
                paired={f'{a}_vs_{b}': paired(cases, a, b, index) for a, b in combinations(modes, 2)})


def evaluate(src, block, split, *, partial=False):
    """Score a folder. Only complete low and high blocks enter published results."""
    src = Path(src)
    meta = read(src/'manifest.json')
    modes, splits, source = protocol(block)
    layouts = list(source(split))
    if partial:
        subset = meta['modes']
        if not subset or len(set(subset)) != len(subset) or not set(subset) <= set(modes):
            raise ValueError('Unknown or repeated policy')
        modes = subset
        layouts = layouts[:len(meta['recordings'])//len(modes)]
    names = sorted(f'{m}-{i:03d}' for i in range(len(layouts)) for m in modes)
    if (not layouts or meta['split'] != split or meta['seed'] != splits[split][0]
            or meta['block'] != block or meta['hz'] != HZ or meta['servo_hz'] != HZ//16
            or meta['stroke_budget'] != BUDGET
            or sorted(modes) != sorted(meta['modes']) or sorted(meta['recordings']) != names):
        raise ValueError('Missing executions or wrong evaluation protocol')
    expected = dict(model_sha256=digest(MODEL), prior_sha256=digest(PRIOR),
                    uniform_sha256=digest(UNIFORM), event_sha256=digest(EVENT), **references(PRIOR))
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError('Controller checkpoint changed since capture')
    scan = _scan(src/'scan.npz', meta['scan_sha256'])
    cases = []
    for i, layout in enumerate(layouts):
        trials = {m: _trial(src, meta, i, m, layout, scan) for m in modes}
        cases.append(dict(case=i, split=split, block=block, **trials))
    return dict(**_study(cases, modes), cases=cases, seed=meta['seed'])


def evaluate_both(root, block):
    cohorts = {s: evaluate(Path(root)/block/s, block, s) for s in ('low', 'high')}
    cases = [r for split in cohorts.values() for r in split['cases']]
    return dict(**_study(cases, protocol(block)[0]), cases=cases, stroke_budget=BUDGET,
                cohorts={s: {k: v for k, v in c.items() if k != 'cases'} for s, c in cohorts.items()})


def _independence():
    """Check the scheduled reset centers against the V41 replay source and each other."""
    seen = set()
    for study, blocks in ((prior_protocol, ('paired', 'holdout', 'reserve')), (protocol, BLOCKS)):
        for block in blocks:
            for split in ('low', 'high'):
                for initial, goal, _ in study(block)[2](split):
                    key = tuple(np.round(np.r_[initial[:, :2].ravel(), goal], 7))
                    if key in seen:
                        raise ValueError('A layout appeared more than once')
                    seen.add(key)
    return len(seen)


def summarize(studies):
    primary = studies['paired']
    full = primary['full']
    trials = [r[m] for block in BLOCKS for r in studies[block]['cases'] for m in protocol(block)[0]]
    complete = previous._telemetry(trials)
    complete.update(search=timing([s['planning_ms'] for r in trials for s in r['searches']]),
                    all_calls=timing([t for r in trials for t in r['planning_ms']]),
                    servo=_servo_summary(trials))
    return dict(layouts=primary['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v38=primary['v38'], full=full, paired=primary['paired'],
                targets=dict(success_rate=full['successes']/full['trials'],
                             at_least_half=2*full['successes'] >= full['trials'],
                             search_p95_under_150_ms=full['search']['p95_under_150_ms']),
                all_runs=complete)


def sources(root):
    return {p.relative_to(root).as_posix(): digest(p)
            for block in BLOCKS for p in sorted((root/block).glob('*/*'))
            if p.suffix in ('.json', '.npz')}


def audit(root, *, publish=False):
    root = Path(root)
    folder = root/'scores'
    _independence()
    before = sources(root)
    if publish:
        if any((folder/f'{k}.json').exists() for k in (*BLOCKS, 'summary', 'sources')):
            raise FileExistsError('Choose a new destination for publication')
    else:
        compare(before, read(folder/'sources.json'), 'captures')
    studies = {k: evaluate_both(root, k) for k in BLOCKS}
    scores = dict(**studies, summary=summarize(studies), sources=before)
    if sources(root) != before:
        raise RuntimeError('Captures changed during scoring')
    for key, result in scores.items():
        target = folder/f'{key}.json'
        if publish:
            save(target, result)
        else:
            compare(result, read(target), key)
    return scores['summary']


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true', help='Write scores for a complete fresh run')
    cli.add_argument('--block', choices=list(BLOCKS))
    cli.add_argument('--split', choices=['low', 'high', 'dev'])
    cli.add_argument('--partial', action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Use --block [--split NAME [--partial]] for inspection, --publish for full runs only')
    if args.split:
        src = args.root/args.block/args.split
        if args.partial and (args.root/'manifest.json').exists():
            src = args.root
        result = evaluate(src, args.block, args.split, partial=args.partial)
        result.pop('cases')
    elif args.block:
        result = evaluate_both(args.root, args.block)
        result.pop('cases')
        result.pop('cohorts')
    else:
        result = audit(args.root, publish=args.publish)
    print(json.dumps(result, indent=2, allow_nan=False))
