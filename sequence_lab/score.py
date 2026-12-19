"""Score paired V38 Franka recordings from measured physics and RGB-D.

The three-push studies keep the V36 success criterion. The five-push study
has a separate denominator. A move or detour is a planner intention. Measure
actual paddle contacts and obstacle motion independently of these labels.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

from fidelity_lab.native import STATS
from object_lab.arm_score import _hand_impulses, _physical_readback
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, HZ, SEED, _evidence, _pose_error
from pose_lab.audit import compare, read
from reach_lab import contact
from reach_lab.arm_score import _timing, _validate
from reach_lab.planner import _routes
from reach_lab.robot import references
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from .actions import focus
from .robot import BLOCKS, MODEL, budget, protocol


def _solver(stats):
    if (set(stats) != set(STATS)
            or any(type(stats[k]) is not int or stats[k] < 0 for k in STATS[:-1])
            or stats['ticks'] <= 0 or stats['ticks'] % 60
            or stats['newton'] != stats['blocks'] + stats['diagonal']
            or max(stats['fallback'], stats['unconverged']) > stats['ticks']
            or not np.isfinite(stats['peak_residual']) or stats['peak_residual'] < 0):
        raise ValueError('Inconsistent contact solver counts')
    return stats


def _decision(plan, mode, remaining):
    if mode == 'v36':
        _validate(plan)
        r = plan['reach']
        body, route = 0, r['route'][r['selected']]
    else:
        r = plan['sequence']
        body, route = r['body'], r['route']
    horizon = len(plan['commands'])
    if (type(body) is not int or body not in (0, 1, 2)
            or route not in ('direct', 'detour', 'move') or (body != 0) != (route == 'move')
            or (mode != 'sequence' and body != 0)
            or not 1 <= horizon <= remaining):
        raise ValueError('Invalid post-probe contact decision')
    return dict(body=body, route=route, horizon=horizon, solver=_solver(r['solver']))


def _check_log(z, log, budget):
    """Match decisions to applied actions, including any final unexecuted stop."""
    plans, actions, obs = log['plans'], z['actions'], z['observed']
    n = len(actions)
    if (n > budget or actions.shape != (n, 5) or not np.isfinite(actions).all()
            or (actions[:, 4] <= 0).any() or obs.shape != (n+1, 3, 7)
            or not np.isfinite(obs[:-1]).all()):
        raise ValueError('Inconsistent action or pose history')
    expected = 'budget' if n == budget else ('planner stop' if np.isfinite(obs[-1]).all() else 'lost pose')
    if log['status'] != expected or len(plans) != n + (expected == 'planner stop'):
        raise ValueError('Inconsistent stop or call count')
    np.testing.assert_array_equal(log['planner_ticks'], z['ticks'][:len(plans)])
    for k, plan in enumerate(plans):
        t = plan['planning_ms']
        if type(t) not in (int, float) or not np.isfinite(t) or t <= 0:
            raise ValueError('Invalid planner wall time')
        cmd = plan['commands']
        if k == n:
            if cmd != []:
                raise ValueError('Stop decision issued a command')
        else:
            if not cmd or np.shape(cmd) != (len(cmd), 5) or not np.isfinite(cmd).all():
                raise ValueError('Invalid action sequence')
            np.testing.assert_array_equal(cmd[0], actions[k])


def _outcome(state, ticks, goal):
    """Terminal target plus both neighbors relative to actual reset, even on stops."""
    miss = 1000*np.linalg.norm(state[ticks, 0, :2]-goal, axis=-1)
    xy = state[:, 1:, :2].astype(float)
    drift = 1000*np.linalg.norm(xy-xy[0], axis=-1)
    final, endpoint, peak = float(miss[-1]), float(drift[ticks].max()), float(drift.max())
    return dict(distance_mm=miss.tolist(), final_mm=final, max_endpoint_mm=endpoint,
                endpoint_mm=drift[ticks].tolist(), peak_mm=peak, breach=endpoint > 20.,
                success=final <= 10. and endpoint <= 20., peak_success=final <= 10. and peak <= 20.)


def _measure_move(z, k, body):
    """Measure displacement during this stroke, distinct from cumulative drift at reset."""
    a, b = z['ticks'][k:k+2]
    before, after = z['state'][[a, b], body, :7]
    return dict(displacement_mm=float(1000*np.linalg.norm(after[:2]-before[:2])),
                turn_deg=float(_pose_error(before[None], after[None])[0, 1]),
                impulse_Ns=float(z['paddle'][a:b, body].sum(dtype=np.float64)))


def _check_shortlist(plan, mode, observed, inferred):
    """Check geometry at the decision frame for the first command of each queue."""
    r = plan['reach'] if mode == 'v36' else plan['sequence']
    n, h, i = len(r['queues']), len(plan['commands']), r['selected']
    u, x = np.asarray(r['queues']), np.asarray(r['paths'])
    bodies = [0]*n if mode == 'v36' else r['bodies']
    if (type(i) is not int or not 0 <= i < n or u.shape != (n, h, 5) or x.shape != (n, 5, h, 3, 7)
            or not np.isfinite(u).all() or not np.isfinite(x).all() or len(bodies) != n
            or any(type(b) is not int or b not in (0, 1, 2) for b in bodies)
            or (mode != 'sequence' and any(bodies)) or bodies[i] != r.get('body', 0)):
        raise ValueError('Malformed finalist set')
    if mode != 'v36':
        counts = ('first_choices', 'move_options', 'expanded', 'screened', 'nominal_hits')
        if (any(type(r[k]) is not int or r[k] < 0 for k in counts)
                or not r['first_choices'] or r['move_options'] > r['first_choices']
                or (mode != 'sequence' and r['move_options'])
                or (any(bodies) and not r['move_options'])
                or h not in (1, 2) or (mode == 'greedy' and h != 1)
                or max(n, r['nominal_hits']) > r['screened']
                or r['expanded'] != (r['screened'] if h == 2 else 0)):
            raise ValueError('Malformed search counts')
        # Nominal first strokes, expanded two-step branches or terminal
        # refinements, then all five material hypotheses per finalist.
        screening = r['first_choices'] + 2*r['expanded'] if h == 2 else r['screened']
        expected = screening + 5*h*n
        if expected != plan['evaluated'] or expected*60 != r['solver']['ticks']:
            raise ValueError('Solver counts omit searches or material hypotheses')
    np.testing.assert_allclose(np.linalg.norm(x[..., 3:], axis=-1), 1., atol=1.e-5)
    np.testing.assert_array_equal(u[i], plan['commands'])
    np.testing.assert_array_equal(x[i, 0], plan['predicted'])
    objective = np.asarray(r['objective_m'])
    if (objective.shape != (n,) or not np.isfinite(objective).all()
            or objective[i] != plan['cost_m'] or i != objective.argmin()):
        raise ValueError('Inconsistent objective or selection')
    geometry = contact.frame(observed, inferred)
    for b in set(bodies):
        first = u[np.asarray(bodies) == b, 0]
        if not contact.screen(focus(geometry, b), first).all():
            raise ValueError('Selected contact body fails the RGB-D geometry screen')
    return r.get('move_options', 0), int(np.count_nonzero(bodies))


def _forecast(plan, step, z, k):
    """Compare just the executed stroke with its nominal-material prediction."""
    predicted = np.asarray(plan['predicted'][0])
    a, b = z['state'][z['ticks'][k:k+2], :, :7]
    delta = 1000*np.linalg.norm(predicted[:, :2]-b[:, :2], axis=1)
    bent = step['body'] == 0 and step['horizon'] > 1
    detour = bent and _routes(predicted[None], z['observed'][k], z['goal'])[0] > .010
    if detour != (step['route'] == 'detour'):
        raise ValueError('Detour label differs from nominal path')
    # Use actual pre-action poses and re-evaluate the same 10 mm offset proxy.
    realized = bent and _routes(b[None], a, z['goal'])[0] > .010
    return dict(target_error_mm=float(delta[0]), neighbor_error_mm=float(delta[1:].mean()),
                measured_detour=bool(realized))


def _trial(src, meta, case, mode, layout, scan):
    stem = src/f'{mode}-{case:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['mode'], log['case'], log['split']) != (mode, case, meta['split']):
        raise ValueError(f'Wrong recording in {stem.name}')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as f:
        z = dict(f)
    limit = meta['stroke_budget']
    _check_log(z, log, limit)
    initial, goal, props = map(np.asarray, layout)
    np.testing.assert_allclose(z['initial'], initial, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(z['goal'], goal, atol=1.e-7, rtol=0.)
    K, T, inferred = scan
    np.testing.assert_array_equal(z['K'], K)
    np.testing.assert_array_equal(z['T'], T)
    n = len(z['actions'])
    if len(z['rgb']) != n+1 or z['rgb'].shape != (*z['depth'].shape, 3):
        raise ValueError('Missing paired RGB-D views')
    poses = np.stack([estimate(rgb, d, K, T, inferred, tabletop=True)
                      for rgb, d in zip(z['rgb'], z['depth'])])
    np.testing.assert_allclose(poses, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    _physical_readback(meta, log['properties'], props)
    sensors = _evidence(z, log)
    ticks, state = z['ticks'], z['state']
    np.testing.assert_allclose(_hand_impulses(ticks, z['paddle']), log['hand_impulse_Ns'],
                               atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(state[..., 3:7], axis=-1), 1., atol=1.e-5)
    # The simulator settles pieces onto the plane from a 0.1 mm gap.
    if (_pose_error(state[0, :, :7], initial) > [1., 1.]).any():
        raise ValueError('Measured reset differs from scheduled layout by over 1 mm or 1 degree')
    errors = _pose_error(poses, state[ticks, :, :7])
    for k in range(1, n):
        plan = log['plans'][k]
        step = _decision(plan, mode, limit-k)
        options, kept = _check_shortlist(plan, mode, poses[k], inferred)
        if step['body']:
            step['move'] = _measure_move(z, k, step['body'])
        sensors[k].update(**step, **_forecast(plan, step, z, k), planning_ms=plan['planning_ms'],
                          move_options=options, shortlisted_moves=kept)
    return dict(**_outcome(state, ticks, goal), status=log['status'], strokes=n,
                planning_ms=[p['planning_ms'] for p in log['plans']], sensors=sensors,
                valid_poses=len(errors), expected_poses=3*(n+1),
                mean_pose_xyz_mm=float(errors[:, 0].mean()) if len(errors) else None)


def _times(values):
    result = _timing(values)
    return dict(**result, over_200_ms=result['decisions']-result['within_200_ms'])


def _summary(rows):
    searches = [s for row in rows for s in row['sensors'][1:]]
    moves = [s['move'] for s in searches if 'move' in s]
    moved = [r for r in rows if any('move' in s for s in r['sensors'])]
    solver = {key: sum(s['solver'][key] for s in searches) for key in STATS[:-1]}
    solver['peak_residual'] = max((s['solver']['peak_residual'] for s in searches), default=None)
    return dict(trials=len(rows), strokes=sum(r['strokes'] for r in rows),
                outcomes=dict(Counter(r['status'] for r in rows)),
                successes=sum(r['success'] for r in rows),
                peak_successes=sum(r['peak_success'] for r in rows),
                within_10_mm=sum(r['final_mm'] <= 10. for r in rows),
                breaches=sum(r['breach'] for r in rows),
                mean_final_mm=float(np.mean([r['final_mm'] for r in rows])),
                mean_drift_mm=float(np.mean([r['max_endpoint_mm'] for r in rows])),
                valid_poses=sum(r['valid_poses'] for r in rows),
                expected_poses=sum(r['expected_poses'] for r in rows),
                routes=dict(Counter(s['route'] for s in searches)),
                measured_detours=sum(s['measured_detour'] for s in searches),
                planned_detours_realized=sum(s['route'] == 'detour' and s['measured_detour'] for s in searches),
                target_error_mm=float(np.mean([s['target_error_mm'] for s in searches])) if searches else None,
                neighbor_error_mm=float(np.mean([s['neighbor_error_mm'] for s in searches])) if searches else None,
                horizons=dict(Counter(str(s['horizon']) for s in searches)),
                moves=dict(commands=len(moves), trials=len(moved), successes=sum(r['success'] for r in moved),
                           with_option=sum(s['move_options'] > 0 for s in searches),
                           with_finalist=sum(s['shortlisted_moves'] > 0 for s in searches),
                           contacts=sum(m['impulse_Ns'] > 1.e-7 for m in moves),
                           mean_displacement_mm=float(np.mean([m['displacement_mm'] for m in moves])) if moves else None,
                           mean_turn_deg=float(np.mean([m['turn_deg'] for m in moves])) if moves else None),
                search=_times([s['planning_ms'] for s in searches]),
                post_probe=_times([t for r in rows for t in r['planning_ms'][1:]]),
                all_calls=_times([t for r in rows for t in r['planning_ms']]), solver=solver)


def _paired(cases, a, b):
    """Positive continuous contrasts favor b. Pair and resample whole layouts."""
    pairs = Counter((r[a]['success'], r[b]['success']) for r in cases)
    gained, lost = pairs[False, True], pairs[True, False]
    n = gained + lost
    exact = min(1., 2*sum(comb(n, k) for k in range(min(gained, lost)+1))/2**n)
    result = dict(layouts=len(cases), gained=gained, lost=lost, both=pairs[True, True],
                  neither=pairs[False, False], exact_mcnemar_p=exact)
    for key in ('final_mm', 'max_endpoint_mm'):
        delta = np.array([r[a][key]-r[b][key] for r in cases])
        draws = np.random.default_rng(SEED).choice(delta, (BOOTSTRAP, len(delta))).mean(1)
        result[key] = dict(mean_reduction=float(delta.mean()),
                           ci95=np.percentile(draws, [2.5, 97.5]).tolist())
    return result


def _study(cases, modes):
    policies = {m: _summary([r[m] for r in cases]) for m in modes}
    pairs = {f'{a}_vs_{b}': _paired(cases, a, b) for a, b in combinations(modes, 2)}
    return dict(layouts=len(cases), **policies, paired=pairs)


def evaluate(src, block, split, *, partial=False):
    """A partial run can diagnose development captures but cannot enter publication."""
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
    limit = budget(block)
    if (not layouts or meta['split'] != split or meta['seed'] != splits[split][0]
            or meta['block'] != block or meta['hz'] != HZ or meta['stroke_budget'] != limit
            or sorted(modes) != sorted(meta['modes']) or sorted(meta['recordings']) != names):
        raise ValueError('Missing matched executions or wrong protocol')
    expected = dict(model_sha256=digest(MODEL), **references(MODEL))
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError('Checkpoint differs from capture manifest')
    scan = _scan(src/'scan.npz', meta['scan_sha256'])
    cases = []
    for i, layout in enumerate(layouts):
        trials = {m: _trial(src, meta, i, m, layout, scan) for m in modes}
        cases.append(dict(case=i, split=split, block=block, **trials))
    return dict(**_study(cases, modes), cases=cases, stroke_budget=limit, seed=meta['seed'])


def evaluate_both(root, block):
    cohorts = {s: evaluate(Path(root)/block/s, block, s) for s in ('low', 'high')}
    rows = [r for split in cohorts.values() for r in split['cases']]
    return dict(**_study(rows, protocol(block)[0]), cases=rows,
                stroke_budget=cohorts['low']['stroke_budget'],
                cohorts={s: {k: v for k, v in c.items() if k != 'cases'} for s, c in cohorts.items()})


def summarize(studies):
    ordinary = studies['robot']['cases'] + studies['confirm']['cases']
    trials = [r[m] for block in BLOCKS for r in studies[block]['cases'] for m in protocol(block)[0]]
    sequence = [r['sequence'] for block in BLOCKS for r in studies[block]['cases']]

    def telemetry(rows):
        # Never pool success or placement across task budgets.
        data = _summary(rows)
        return {k: data[k] for k in ('trials', 'strokes', 'outcomes', 'valid_poses', 'expected_poses',
                                     'search', 'post_probe', 'all_calls', 'solver')}

    return dict(ordinary=_study(ordinary, ('v36', 'sequence')), all_runs=telemetry(trials),
                sequence_runs=telemetry(sequence))


def sources(root):
    return {p.relative_to(root).as_posix(): digest(p)
            for block in BLOCKS for p in sorted((root/block).glob('*/*'))
            if p.suffix in ('.json', '.npz')}


def audit(root, *, publish=False):
    root = Path(root)
    folder = root/'scores'
    path = folder/'sources.json'
    before = sources(root)
    if publish:
        if any((folder/f'{k}.json').exists() for k in (*BLOCKS, 'summary', 'sources')):
            raise FileExistsError('Use a new score destination')
    else:
        compare(before, read(path), 'captures')
    studies = {k: evaluate_both(root, k) for k in BLOCKS}
    scores = dict(**studies, summary=summarize(studies))
    if sources(root) != before:
        raise RuntimeError('Captures changed during scoring')
    for key, result in scores.items():
        target = folder/f'{key}.json'
        if publish:
            save(target, result)
        else:
            compare(result, read(target), key)
    if publish:
        save(path, before)
    return scores['summary']


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true', help='Write new score files in an unpublished run')
    args = cli.parse_args()
    print(json.dumps(audit(args.root, publish=args.publish), indent=2, allow_nan=False))
