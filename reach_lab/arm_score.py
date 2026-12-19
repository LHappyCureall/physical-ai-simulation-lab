"""Replay the RGB-D decisions and score V35–V36 on paired independent resets.

Every new decision is regenerated from its pre-action observations. The default
CPU audit uses archived CUDA proposals only for V34. With --gpu the V34 baseline
is also regenerated. All timings describe the recorded executions.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import partial
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from adjoint_lab.arm_score import _array
from fidelity_lab import arm_score as v34
from implicit_lab import arm_score as v26
from shooting_lab.arm_score import DEADLINE_MS
from spatial_lab import arm_score as base
from .contact import frame, primitive, screen
from .robot import MODES, SPLITS, V22_WEIGHTS, arm_layout, protocol, references


def _validate(decision):
    """Check the candidate set, score minimizer and cumulative verifier diagnostics."""
    r = decision['reach']
    k, h = len(r['queues']), len(decision['commands'])
    i = r['selected']
    if not k or h not in (1, 2) or type(i) is not int or not 0 <= i < k:
        raise ValueError('Invalid reachability decision')
    u = _array(r['queues'], (k, h, 5))
    x = _array(r['paths'], (k, 5, h, 3, 7))
    np.testing.assert_allclose(np.linalg.norm(x[..., 3:], axis=-1), 1., atol=1.e-5)
    if r['primitive'] != [primitive(q[0]) for q in u]:
        raise ValueError('Mislabeled push direction')
    if len(r['route']) != k or set(r['route'])-{'direct', 'detour'}:
        raise ValueError('Invalid route label')
    counts = ('first_choices', 'side_options', 'screened', 'continuations', 'nominal_hits')
    if (any(type(r[key]) is not int or r[key] < 0 for key in counts)
            or not 0 < r['first_choices'] or r['side_options'] > r['first_choices']
            or max(k, r['nominal_hits']) > r['screened']
            or r['continuations'] != (r['screened'] if h == 2 else 0)):
        raise ValueError('Inconsistent reachability counts')
    _array(r['q'], (k,))
    risk = _array(r['risk'], (k,))
    if not np.all((risk >= 0.) & (risk <= 1.)):
        raise ValueError('Expected breach probabilities')
    objective = _array(r['objective_m'], (k,))
    if i != int(objective.argmin()):
        raise ValueError('Recorded winner is not the objective minimizer')
    np.testing.assert_allclose(decision['cost_m'], objective[i], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(decision['commands'], u[i], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(decision['predicted'], x[i, 0], atol=1.e-10, rtol=0.)
    stats = r['solver']
    # Single-material first contacts, every continuation or extra terminal
    # refinement, and the complete five-point finalist set.
    preliminary = r['first_choices']+2*r['continuations'] if h == 2 else r['screened']
    if (set(stats) != set(v34.COUNTS+('peak_residual',))
            or any(type(stats[key]) is not int or stats[key] < 0 for key in v34.COUNTS)
            or stats['ticks'] != 60*(preliminary+k*h*5) or stats['ticks'] != 60*decision['evaluated']
            or stats['blocks']+stats['diagonal'] != stats['newton']
            or max(stats['fallback'], stats['unconverged']) > stats['ticks']
            or _array(stats['peak_residual'], ()) < 0.):
        raise ValueError('Inconsistent contact solver diagnostics')


def _check_plan(record, replay):
    base._check_plan(record, replay)
    t = record.get('planning_ms')
    if type(t) not in (int, float) or not np.isfinite(t) or t <= 0:
        raise ValueError('Invalid planner timing')
    if 'reach' not in replay:
        if 'reach' in record:
            raise ValueError('Unexpected reachability search')
        v34._check_plan(record, replay)
        return
    a, b = record.get('reach'), replay['reach']
    if not isinstance(a, dict) or a.keys() != b.keys():
        raise ValueError('Incomplete reachability trace')
    _validate(record)
    if any(a[k] != b[k] for k in ('selected', 'primitive', 'route')):
        raise ValueError('Search result changed in replay')
    for key in v34.COUNTS:
        if a['solver'][key] != b['solver'][key]:
            raise ValueError('Solver counts differ in replay')
    np.testing.assert_allclose(a['solver']['peak_residual'], b['solver']['peak_residual'],
                               rtol=1.e-4, atol=1.e-7)
    for key in a.keys()-{'selected', 'primitive', 'route', 'solver'}:
        actual = _array(a[key])
        np.testing.assert_allclose(actual, _array(b[key], actual.shape), atol=1.e-6, rtol=1.e-5)


def _stroke(sensor, decision, z, k):
    v26._stroke(sensor, decision, z, k)
    if not k:
        return
    if 'reach' in decision:
        r = decision['reach']
        index = r['selected']
        route, solver = r['route'][index], r['solver']
        q, risk = r['q'][index], r['risk'][index]
        counts = {key: r[key] for key in ('first_choices', 'side_options', 'continuations', 'screened', 'nominal_hits')}
    else:
        r = decision['coupled']
        index = r['selected']
        route, solver = None, decision['review']['solver']
        q = risk = None
        counts = {}
    paths = np.asarray(r['paths'])
    tip = paths[:, 0, -1, 0, :2]
    origin = z['observed'][0]
    shift = paths[:, 0, :, 1:, :2]-origin[1:, :2]
    feasible = ((np.linalg.norm(tip-z['goal'], axis=-1) <= .010)
                & (np.linalg.norm(shift, axis=-1).max((1, 2)) <= .020))
    lo, hi = z['ticks'][k:k+2]
    measured = z['state'][hi, :, :7]
    drift = 1000.*(measured[1:, :2]-z['state'][0, 1:, :2])
    forecast = v34._errors(paths[index, 0, 0], origin, measured, drift, sensor['neighbor_peak_mm'])
    cmd = z['actions'][k]
    push = lo+np.flatnonzero(z['phase'][lo:hi] == 2)
    actual = z['tcp'][[push[0], push[-1]+1], :2].ravel()
    sensor.update(planning_ms=decision['planning_ms'], reach=dict(
        candidates=len(paths), horizon=paths.shape[2], remaining=base.BUDGET-k,
        feasible=int(feasible.sum()), chosen_hit=bool(feasible[index]),
        selected=index, primitive=primitive(cmd), measured_primitive=primitive(actual),
        route=route, q=q, risk=risk, solver=solver, **forecast, **counts))


def _trial(src, split, i, mode, *args, gpu, modes):
    plans = base._load(src/f'{mode}-{i:03d}.json')['plans']

    def replay(rgb, depth, K, T, goal, m, models, inferred, impulses):
        if m == 'v34':
            return v34._replay(rgb, depth, K, T, goal, 'full', models, inferred, impulses,
                               plans=plans, gpu=gpu, modes=('full',))
        from . import planner

        def decide(*inputs):
            result = planner.plan(*inputs)
            if inputs[-1] and result['commands']:
                commands = np.asarray(result['reach']['queues'])[:, 0]
                if not screen(frame(inputs[0], inferred), commands).all():
                    raise ValueError('A first action fails the scanned contact screen')
            return result

        return base._replay(rgb, depth, K, T, goal, m, models, inferred, impulses, modes=modes, planner=decide)

    check = v34._check_plan if mode == 'v34' else _check_plan
    result, actions, errors = base._trial(src, split, i, mode, *args, replay=replay, check_plan=check, stroke=_stroke)
    result.update(planning_ms=[p['planning_ms'] for p in plans], source_split=split,
                  max_endpoint_mm=max((s['neighbor_endpoint_mm'] for s in result['sensors']), default=0.),
                  peak_mm=max((s['neighbor_peak_mm'] for s in result['sensors']), default=0.))
    return result, actions, errors


def _timing(values):
    t = np.asarray(values)
    if not len(t):
        return dict(decisions=0, within_200_ms=0, fraction_200_ms=None, mean_ms=None,
                    median_ms=None, p95_ms=None, max_ms=None)
    return dict(decisions=len(t), within_200_ms=int((t <= DEADLINE_MS).sum()),
                fraction_200_ms=float((t <= DEADLINE_MS).mean()), mean_ms=float(t.mean()),
                median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)), max_ms=float(t.max()))


def _reach_summary(searches):
    rows = [s['reach'] for s in searches]
    result = dict(searches=len(rows), candidates=sum(r['candidates'] for r in rows),
                  feasible=sum(r['feasible'] for r in rows), with_hit=sum(r['feasible'] > 0 for r in rows),
                  chosen_hits=sum(r['chosen_hit'] for r in rows), rescues=sum(r['horizon'] < r['remaining'] for r in rows))
    if not rows:
        return result
    for key in ('first_choices', 'side_options', 'continuations', 'screened', 'nominal_hits'):
        if key in rows[0]:
            result[key] = sum(r[key] for r in rows)
    if 'side_options' in rows[0]:
        result['with_side_option'] = sum(r['side_options'] > 0 for r in rows)
        result['with_nominal_hit'] = sum(r['nominal_hits'] > 0 for r in rows)
    solver = {k: sum(r['solver'][k] for r in rows) for k in v34.COUNTS}
    solver['peak_residual'] = max(r['solver']['peak_residual'] for r in rows)
    errors = np.array([r['drift_error_mm'] for r in rows])
    risk = [(s['reach']['risk'], s['neighbor_endpoint_mm'] > v26.LIMIT_MM) for s in searches
            if s['reach']['risk'] is not None]
    result.update(
        solver=solver, drift_mae_mm=float(np.mean(abs(errors))), drift_bias_mm=float(errors.mean()),
        peak_mae_mm=float(np.mean([abs(r['peak_error_mm']) for r in rows])),
        target_xy_mae_mm=float(np.mean([r['target_xy_mm'] for r in rows])),
        neighbor_xy_mae_mm=float(np.mean([r['neighbor_xy_mm'] for r in rows])),
        primitive=dict(Counter(r['primitive'] for r in rows)),
        measured_primitive=dict(Counter(r['measured_primitive'] for r in rows)),
        routes=dict(Counter(r['route'] for r in rows if r['route'] is not None)),
        risk_brier=float(np.mean([(x-y)**2 for x, y in risk])) if risk else None,
        mean_risk=float(np.mean([x for x, y in risk])) if risk else None,
        next_breaches=sum(s['neighbor_endpoint_mm'] > v26.LIMIT_MM for s in searches))
    return result


def _mode_summary(rows):
    result = v26._mode_summary(rows)
    result.pop('mpc')
    calls = [s for row in rows for s in row['sensors'] if 'reach' in s]
    horizons = {str(h): [s for s in calls if s['reach']['horizon'] == h] for h in (1, 2)}
    result.update(timing=_timing([t for row in rows for t in row['planning_ms']]),
                  postprobe_timing=_timing([t for row in rows for t in row['planning_ms'][1:]]),
                  search_timing=_timing([s['planning_ms'] for s in calls]),
                  by_horizon={k: _timing([s['planning_ms'] for s in group]) for k, group in horizons.items()},
                  reach=_reach_summary(calls), reach_by_horizon={k: _reach_summary(v) for k, v in horizons.items()},
                  completed_three=sum(r['strokes'] == base.BUDGET for r in rows),
                  within_10_mm_and_peak=sum(r['final_mm'] <= 10 and r['peak_mm'] <= v26.LIMIT_MM for r in rows))
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision, *, modes=MODES):
    result = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=modes, summary=_mode_summary)
    result.update(deadline_ms=DEADLINE_MS, limit_mm=v26.LIMIT_MM)
    for a, b in combinations(modes, 2):
        def endpoint(mode):
            return np.array([r[mode]['max_endpoint_mm'] for r in records])
        def success(mode):
            return (endpoint(mode) <= v26.LIMIT_MM) & np.array([r[mode]['final_mm'] <= 10 for r in records])

        x, y = endpoint(a), endpoint(b)
        rng = np.random.default_rng(base.SEED)
        ci = np.percentile(rng.choice(x-y, (base.BOOTSTRAP, len(x))).mean(1), [2.5, 97.5])
        result['paired'][f'{a}_vs_{b}'].update(
            drift_improvement_mm=float(np.mean(x-y)), drift_ci95_mm=ci.tolist(),
            breaches_prevented=int(((x > v26.LIMIT_MM) & (y <= v26.LIMIT_MM)).sum()),
            breaches_added=int(((x <= v26.LIMIT_MM) & (y > v26.LIMIT_MM)).sum()),
            successes_gained=int((~success(a) & success(b)).sum()),
            successes_lost=int((success(a) & ~success(b)).sum()))
    return result


def evaluate(src, weights_path, split, gpu=False, confirm=False):
    """Check every paired layout from reset to stop, including misses and timing overruns."""
    from . import planner
    modes, splits, layouts = protocol(confirm)
    meta = base._load(Path(src)/'manifest.json')
    if meta['seed'] != splits[split][0] or meta.get('confirm') != confirm:
        raise ValueError('Incorrect V36 experiment or reset seed')
    digests = references(weights_path)
    if any(meta.get(k) != sha for k, sha in digests.items()):
        raise ValueError('A reference or residual checkpoint changed after capture')
    setup = {k: meta[k] for k in ('model_load_ms', 'warmup_ms', 'setup_ms')}
    if not isinstance(setup['setup_ms'], dict) or not setup['setup_ms']:
        raise ValueError('Missing preparation timings')
    for t in [setup['model_load_ms'], setup['warmup_ms'], *setup['setup_ms'].values()]:
        if type(t) not in (int, float) or t < 0 or not np.isfinite(t):
            raise ValueError('Invalid setup timing')
    ready = False

    def trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest):
        nonlocal ready
        if not ready:
            planner.warmup(models, inferred, gpu=gpu)
            ready = True
        return _trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest,
                      gpu=gpu, modes=modes)

    scores = base.evaluate(src, weights_path, split, modes=modes, layout_source=layouts, shapes=arm_layout,
                           baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=planner.load_models,
                           trial=trial, summarize=partial(_summarize, modes=modes))
    scores.update(**digests, setup=setup, confirm=confirm)
    return scores


def combine(cohorts, confirm=False):
    modes, splits, _ = protocol(confirm)
    if set(cohorts) != {'low', 'high'} or any(
            c.get('confirm') != confirm or set(MODES).intersection(c) != set(modes)
            for c in cohorts.values()):
        raise ValueError('Expected complete paired V36 cohorts in the same study')
    keys = ('v22_sha256', 'v23_sha256', 'v29_sha256', 'v32_sha256', 'v33_sha256', 'residual_sha256')
    if any(cohorts['low'][k] != cohorts['high'][k] for k in keys):
        raise ValueError('Reference checkpoints changed between cohorts')
    result = base._combine(cohorts, summarize=partial(_summarize, modes=modes),
                           digest_key='v22_sha256', splits=splits)
    result.update({k: cohorts['low'][k] for k in keys}, confirm=confirm)
    return result


def evaluate_both(root, weights_path, gpu=False, confirm=False):
    return combine({s: evaluate(Path(root)/s, weights_path, s, gpu, confirm) for s in ('low', 'high')}, confirm)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    parser.add_argument('--gpu', action='store_true', help='Regenerate CUDA shooting proposals for V34')
    study = parser.add_mutually_exclusive_group()
    study.add_argument('--confirm', action='store_true', help='Score the independent baseline vs Full cohort')
    study.add_argument('--lateral', dest='confirm', action='store_const', const='lateral')
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights, args.gpu, args.confirm) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split, args.gpu, args.confirm))
    print(json.dumps(out, indent=2, allow_nan=False))
