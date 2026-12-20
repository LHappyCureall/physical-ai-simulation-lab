"""Audit V40 closed-loop Panda captures with a continuous 20 mm neighbor limit.

All resets, lost observations, early stops and solver flags remain in the
denominator. A forecast gets an outcome only when its first stroke was applied.
Paired comparisons use only the dedicated four-controller study.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from fidelity_lab.native import STATS
from object_lab.arm_score import _hand_impulses, _physical_readback
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import HZ, _evidence, _pose_error
from pose_lab.audit import compare, read
from reach_lab import contact
from reach_lab.robot import references
from sequence_lab import score as base
from sequence_lab.actions import focus
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from .robot import BLOCKS, BUDGET, MODEL, PRIOR, protocol
from .score_metrics import calibration, forecast, measurements, paired


def _finite(value):
    return type(value) in (float, int) and np.isfinite(value)


def _review(plan, mode, remaining, pose, inferred, *, shared=False):
    """Check all verified queues, including rejected plans in a risk stop."""
    trace = plan['horizon']
    levels, finals = trace['levels'], trace['finalists']
    if (len(levels) != trace['h'] or not 1 <= trace['h'] <= trace['cap'] <= remaining
            or (mode == 'short' and trace['cap'] != 1)):
        raise ValueError('Inconsistent depth cap')
    expected = 0
    for h, level in enumerate(levels, 1):
        n = level['verified']
        if (level['h'] != h or not 0 <= n <= level['safe'] <= level['proposed']
                or n != sum(len(f['commands']) == h for f in finals)):
            raise ValueError('Invalid search frontier')
        expected += (1 if shared else h)*level['proposed'] + 5*h*n
    if plan['evaluated'] != expected:
        raise ValueError('Solver count differs from frontier and five-point verification')
    allowed = []
    geometry = contact.frame(pose, inferred)
    for i, f in enumerate(finals):
        n = len(f['commands'])
        raw = np.asarray(f['raw_peaks_mm'])
        if (not 1 <= n <= len(levels) or np.shape(f['commands']) != (n, 5)
                or np.shape(f['path']) != (n, 3, 7) or raw.shape != (5, n)
                or not all(np.isfinite(f[k]).all() for k in ('commands', 'path', 'raw_peaks_mm'))
                or raw.min() < 0 or not _finite(f['peak_mm']) or f['peak_mm'] < raw.max()-1.e-8
                or not _finite(f['cost_m']) or f['feasible'] != (f['peak_mm'] <= 20.)):
            raise ValueError('Invalid trajectory peak or finalist')
        if mode == 'physics' and (f['q'] != 0. or f['risk'] != 0.):
            raise ValueError('Physics ablation used a learned score')
        if not contact.screen(focus(geometry, f['body']), np.asarray(f['commands'][:1]))[0]:
            raise ValueError('Invalid first contact in a verified trajectory')
        if f['feasible']:
            allowed.append(i)
    chosen = min(allowed, key=lambda j: finals[j]['cost_m'], default=None)
    if chosen != trace['selected'] or bool(plan['commands']) != bool(allowed):
        raise ValueError('Mismatch between risk-constrained selection and execution')
    if chosen is not None:
        win = finals[chosen]
        if (any(trace[k] != win[k] for k in ('body', 'q', 'risk', 'peak_mm'))
                or plan['cost_m'] != win['cost_m'] or plan['commands'] != win['commands']
                or plan['predicted'] != win['path']):
            raise ValueError('Executed sequence differs from its finalist record')
    return len(allowed)


def _decision(plan, mode, remaining, pose, inferred, *, shared=False):
    """Separate deliberate stops that incurred search cost from pre-search stops."""
    commands = plan['commands']
    if mode == 'v38':
        if not commands:
            return None
        record = base._decision(plan, 'sequence', remaining)
        base._check_shortlist(plan, 'sequence', pose, inferred)
        record.update(risk=None, q=None, predicted_peak_mm=None)
    elif 'horizon' in plan:
        r = plan['horizon']
        stats = base._solver(r['solver'])
        if (type(r['h']) is not int or not 1 <= r['h'] <= remaining
                or len(commands) > r['h'] or plan['evaluated']*60 != stats['ticks']):
            raise ValueError('Invalid search depth or solver count')
        if commands:
            if (type(r['body']) is not int or r['body'] not in (0, 1, 2)
                    or r['route'] not in ('move', 'detour', 'direct')
                    or (r['body'] != 0) != (r['route'] == 'move')
                    or not _finite(r['peak_mm']) or r['peak_mm'] < 0.
                    or not _finite(r['q']) or not _finite(r['risk']) or not 0. <= r['risk'] <= 1.):
                raise ValueError('Inconsistent executed decision')
        elif r['route'] != 'stop' or any(r[k] is not None for k in ('body', 'risk', 'q', 'peak_mm')):
            raise ValueError('A rejected queue has no measured first action')
        allowed = _review(plan, mode, remaining, pose, inferred, shared=shared)
        # Physics mode supplies zeros solely to neutralize the score terms.
        record = dict(horizon=r['h'], body=r['body'], route=r['route'],
                      q=None if mode == 'physics' else r['q'],
                      risk=None if mode == 'physics' else r['risk'],
                      predicted_peak_mm=r['peak_mm'], solver=stats,
                      verified=len(r['finalists']), allowed=allowed)
        if commands:
            # This is the first stroke under the central material point. The
            # whole-queue bound above includes actions that may be replanned.
            selected = r['finalists'][r['selected']]
            record['nominal_first_peak_mm'] = selected['raw_peaks_mm'][0][0]
    elif commands:
        raise ValueError('Missing horizon trace')
    else:
        return None
    record.update(planning_ms=plan['planning_ms'], queue_length=len(commands))
    return record


def _trial(src, meta, i, mode, layout, scan):
    stem = src/f'{mode}-{i:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['mode'], log['case'], log['split']) != (mode, i, meta['split']):
        raise ValueError(f'Incorrect trial identity in {stem.name}')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        z = dict(archive)
    base._check_log(z, log, BUDGET)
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
    outcome, strokes = measurements(z)
    for sensor, row in zip(sensors, strokes):
        row['paddle_Ns'] = sensor['paddle_Ns']
    searches = []
    for k, plan in enumerate(log['plans'][1:], 1):
        item = _decision(plan, mode, BUDGET-k, poses[k], inferred)
        if item is None:
            continue
        searches.append(item)
        if k < n:
            predicted = np.asarray(plan['predicted'])
            if predicted.shape != (item['queue_length'], 3, 7) or not np.isfinite(predicted).all():
                raise ValueError('Missing aligned post-probe forecasts')
            row = strokes[k]
            item.update(**forecast(predicted[0], state[ticks[k+1]]),
                        measured_peak_mm=row['peak_mm'], pair_contact=row['pair_contact'],
                        consecutive=row['pair_contact'] and strokes[k-1]['pair_contact'])
            if item['body']:
                item['move'] = base._measure_move(z, k, item['body'])
    stop = log['plans'][-1]['reason'] if log['status'] == 'planner stop' else None
    return dict(**outcome, status=log['status'], stop_reason=stop, strokes=strokes, searches=searches,
                planning_ms=[p['planning_ms'] for p in log['plans']],
                valid_poses=len(errors), expected_poses=3*(n+1),
                mean_pose_xyz_mm=float(errors[:, 0].mean()) if len(errors) else None,
                mean_pose_deg=float(errors[:, 1].mean()) if len(errors) else None)


def _telemetry(rows):
    searches = [s for r in rows for s in r['searches']]
    solver = {k: sum(s['solver'][k] for s in searches) for k in STATS[:-1]}
    solver['peak_residual'] = max((s['solver']['peak_residual'] for s in searches), default=None)
    return dict(trials=len(rows), strokes=sum(len(r['strokes']) for r in rows),
                physics_ticks=sum(r['physics_ticks'] for r in rows),
                outcomes=dict(Counter(r['status'] for r in rows)),
                stop_reasons=dict(Counter(r['stop_reason'] for r in rows if r.get('stop_reason'))),
                valid_poses=sum(r['valid_poses'] for r in rows),
                expected_poses=sum(r['expected_poses'] for r in rows),
                search=base._times([s['planning_ms'] for s in searches]),
                search_stops=sum(s['route'] == 'stop' for s in searches),
                post_probe=base._times([t for r in rows for t in r['planning_ms'][1:]]),
                all_calls=base._times([t for r in rows for t in r['planning_ms']]), solver=solver)


def _errors(applied):
    keys = ('target_error_mm', 'neighbor_error_mm', 'target_xyz_mm', 'neighbor_xyz_mm',
            'target_error_deg', 'neighbor_error_deg')
    return dict(n=len(applied), **{k: float(np.mean([s[k] for s in applied])) if applied else None
                                  for k in keys})


def _summary(rows):
    searches = [s for row in rows for s in row['searches']]
    applied = [s for s in searches if s['queue_length']]
    moves = [s['move'] for s in applied if 'move' in s]
    moved = [r for r in rows if any('move' in s for s in r['searches'])]
    guarded = [s for s in applied if 'nominal_first_peak_mm' in s]
    peak_errors = [abs(s['nominal_first_peak_mm']-s['measured_peak_mm']) for s in guarded]
    risk = [s for s in applied if s['risk'] is not None]
    strokes = [s for r in rows for s in r['strokes']]
    hits = sum(r['success'] for r in rows)
    ci = binomtest(hits, len(rows)).proportion_ci(method='wilson')
    return dict(**_telemetry(rows), successes=hits, wilson_ci95=[float(ci.low), float(ci.high)],
                endpoint_successes=sum(r['endpoint_success'] for r in rows),
                within_10_mm=sum(r['final_mm'] <= 10. for r in rows),
                transverse_over_10_mm=sum(r['transverse_mm'] is not None and abs(r['transverse_mm']) > 10.
                                          for r in rows),
                breaches=sum(r['peak_mm'] > 20. for r in rows),
                endpoint_breaches=sum(r['max_endpoint_mm'] > 20. for r in rows),
                missed_by_endpoints=sum(r['peak_mm'] > 20. >= r['max_endpoint_mm'] for r in rows),
                mean_final_mm=float(np.mean([r['final_mm'] for r in rows])),
                mean_peak_mm=float(np.mean([r['peak_mm'] for r in rows])),
                mean_drift_mm=float(np.mean([r['max_endpoint_mm'] for r in rows])),
                routes=dict(Counter(s['route'] for s in applied)),
                horizons=dict(Counter(str(s['horizon']) for s in searches)),
                selected_lengths=dict(Counter(str(s['queue_length']) for s in applied)),
                verification=dict(reviewed=sum(s.get('verified', 0) for s in searches),
                                  allowed=sum(s.get('allowed', 0) for s in searches),
                                  applied=len(guarded),
                                  applied_breaches=sum(s['measured_peak_mm'] > 20. for s in guarded),
                                  first_peak_mae_mm=float(np.mean(peak_errors)) if peak_errors else None),
                moves=dict(commands=len(moves), trials=len(moved), successes=sum(r['success'] for r in moved),
                           contacts=sum(m['impulse_Ns'] > 1.e-7 for m in moves),
                           mean_displacement_mm=float(np.mean([m['displacement_mm'] for m in moves])) if moves else None,
                           mean_turn_deg=float(np.mean([m['turn_deg'] for m in moves])) if moves else None),
                events=dict(pair_strokes=sum(s['pair_contact'] for s in strokes),
                            target_pair_strokes=sum(s['target_pair'] for s in strokes),
                            simultaneous_strokes=sum(s['simultaneous'] for s in strokes),
                            mean_turn_deg=float(np.mean([s['target_turn_deg'] for s in strokes])) if strokes else None,
                            contact_onsets=sum(s['contact_onsets'] for s in strokes)),
                forecast=_errors(applied), on_contact=_errors([s for s in applied if s['pair_contact']]),
                consecutive=_errors([s for s in applied if s['consecutive']]),
                risk=calibration([s['risk'] for s in risk], [s['measured_peak_mm'] > 20. for s in risk]))


def _study(cases, modes):
    return dict(layouts=len(cases), **{m: _summary([r[m] for r in cases]) for m in modes},
                paired={f'{a}_vs_{b}': paired(cases, a, b) for a, b in combinations(modes, 2)})


def evaluate(src, block, split, *, partial=False):
    """Score a single folder. Partial development runs are excluded from publication."""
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
            or meta['block'] != block or meta['hz'] != HZ or meta['stroke_budget'] != BUDGET
            or sorted(modes) != sorted(meta['modes']) or sorted(meta['recordings']) != names):
        raise ValueError('Missing executions or wrong evaluation protocol')
    expected = dict(model_sha256=digest(MODEL), prior_sha256=digest(PRIOR), **references(PRIOR))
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


def summarize(studies):
    trials = [r[m] for block in BLOCKS for r in studies[block]['cases'] for m in protocol(block)[0]]
    full = [r['full'] for block in BLOCKS for r in studies[block]['cases']]
    return dict(full=_summary(full), all_runs=_telemetry(trials))


def sources(root):
    return {p.relative_to(root).as_posix(): digest(p)
            for block in BLOCKS for p in sorted((root/block).glob('*/*'))
            if p.suffix in ('.json', '.npz')}


def audit(root, *, publish=False):
    root = Path(root)
    folder = root/'scores'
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
    cli.add_argument('--publish', action='store_true', help='Write score files for a new run')
    args = cli.parse_args()
    print(json.dumps(audit(args.root, publish=args.publish), indent=2, allow_nan=False))
