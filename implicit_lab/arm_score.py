"""Audit V26 choices and score measured neighbor displacement at 240 Hz."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from recursive_lab import arm_score as previous
from spatial_lab import arm_score as base
from . import planner
from .robot import MODES, SPLITS, V22_WEIGHTS, arm_layout, robot


LIMIT_MM = planner.LIMIT*1000


def _check_plan(record, replay):
    previous._check_plan(record, replay)
    a, b = record.get('mpc'), replay.get('mpc')
    if a is None and b is None:
        return
    if not isinstance(a, dict) or not isinstance(b, dict) or a.keys() != b.keys():
        raise ValueError('Incomplete scenario trace')
    exact = ('mode', 'selected', 'unconstrained', 'fallback', 'guarded', 'alpha', 'limit_m')
    for key in exact:
        if type(a[key]) is not type(b[key]) or a[key] != b[key]:
            raise ValueError(f'Inconsistent scenario field {key}')
    for key in a.keys()-set(exact):
        x, y = np.asarray(a[key], float), np.asarray(b[key], float)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Invalid scenario field {key}')
        np.testing.assert_allclose(x, y, rtol=1.e-4, atol=1.e-5)
    # Recompute the logged tail integral independently of the planner's vectorization.
    post = np.asarray(record['hypotheses'])
    drift = np.asarray(a['selected_drift_m'])
    expected = np.asarray(a['expected_cost_m'])
    risk = np.asarray(a['cvar_m'])
    pick = a['selected']
    if (post.shape != (len(planner.search.GRID),) or not np.isclose(post.sum(), 1.)
            or drift.shape != (len(post), len(record['commands'])) or (drift < 0).any()):
        raise ValueError('Invalid material posterior or drift trajectory')
    for values, prefix in [(drift[:, 0], 'next_'), (drift.max(1), '')]:
        left = 1.-a['alpha']
        integral = 0.
        for value, weight in sorted(zip(values, post), reverse=True):
            used = min(left, weight)
            integral += used*value
            left -= used
        cvar = integral/(1.-a['alpha'])
        np.testing.assert_allclose(a[prefix+'cvar_m'][pick], cvar, atol=1.e-10)
        np.testing.assert_allclose(a[prefix+'probability'][pick], post[values > a['limit_m']].sum())
    feasible = np.flatnonzero(risk <= a['limit_m'])
    constrained = a['mode'] == 'risk'
    if a['fallback'] != (constrained and not len(feasible)):
        raise ValueError('Invalid fallback flag')
    if a['fallback']:
        if risk[pick] != risk.min():
            raise ValueError('Fallback must minimize risk')
    elif constrained and pick not in feasible:
        raise ValueError('Selected an infeasible queue despite feasible alternatives')
    np.testing.assert_allclose(record['commands'], a['queues'][pick], atol=1.e-10)
    np.testing.assert_allclose(record['cost_m'], expected[pick], atol=1.e-10)


def _stroke(sensor, decision, z, k):
    previous._stroke(sensor, decision, z, k)
    lo, hi = z['ticks'][k:k+2]
    neighbors = z['state'][lo:hi+1, 1:, :2]
    initial = z['state'][0, 1:, :2]
    drift = 1000*np.linalg.norm(neighbors-initial, axis=-1)
    sensor.update(neighbor_endpoint_mm=float(drift[-1].max()), neighbor_peak_mm=float(drift.max()))
    a = decision.get('mpc')
    if a is None:
        return
    i, plain = a['selected'], a['unconstrained']
    queues = np.asarray(a['queues'])
    sensor['mpc'] = dict(
        candidates=len(queues), horizon=queues.shape[1], guarded=a['guarded'], fallback=a['fallback'],
        changed_queue=i != 0, changed_push=not base._match(queues[i, 0], queues[0, 0]),
        changed_vs_expected=i != plain, push_changed_vs_expected=not base._match(queues[i, 0], queues[plain, 0]),
        feasible=int((np.asarray(a['cvar_m']) <= planner.LIMIT).sum()),
        expected_choice_cvar_mm=1000*a['cvar_m'][plain],
        cvar_mm=1000*a['cvar_m'][i], probability=a['probability'][i],
        next_cvar_mm=1000*a['next_cvar_m'][i], next_probability=a['next_probability'][i])


def _replay(*args):
    return base._replay(*args, modes=MODES, planner=planner.plan)


def _trial(*args):
    result, actions, errors = base._trial(*args, replay=_replay, check_plan=_check_plan, stroke=_stroke)
    sensors = result['sensors']
    result['max_endpoint_mm'] = max((s['neighbor_endpoint_mm'] for s in sensors), default=0.)
    result['peak_mm'] = max((s['neighbor_peak_mm'] for s in sensors), default=0.)
    return result, actions, errors


def _mode_summary(rows):
    result = previous._mode_summary(rows)
    post = [s for row in rows for s in row['sensors'] if 'mpc' in s]
    choices = [s['mpc'] for s in post]
    metrics = {key: float(np.mean([a[key] for a in choices])) if choices else None
               for key in ('cvar_mm', 'probability', 'next_cvar_mm', 'next_probability', 'expected_choice_cvar_mm')}
    totals = {key: sum(a[key] for a in choices) for key in
              ('candidates', 'guarded', 'fallback', 'changed_queue', 'changed_push',
               'changed_vs_expected', 'push_changed_vs_expected')}
    hits = np.array([s['neighbor_endpoint_mm'] > LIMIT_MM for s in post])
    probabilities = np.array([a['next_probability'] for a in choices])
    mpc = dict(decisions=len(post), **totals, **metrics,
               predicted_breaches=sum(a['cvar_mm'] > LIMIT_MM for a in choices),
               observed_breaches=int(hits.sum()),
               next_brier=float(np.mean((probabilities-hits)**2)) if choices else None)
    result.update(mean_max_endpoint_mm=float(np.mean([r['max_endpoint_mm'] for r in rows])),
                  mean_peak_mm=float(np.mean([r['peak_mm'] for r in rows])),
                  endpoint_violations=sum(r['max_endpoint_mm'] > LIMIT_MM for r in rows),
                  peak_violations=sum(r['peak_mm'] > LIMIT_MM for r in rows),
                  within_10_mm_and_limit=sum(r['max_endpoint_mm'] <= LIMIT_MM and r['final_mm'] <= 10.
                                             for r in rows), mpc=mpc)
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    result = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=MODES, summary=_mode_summary)
    result.update(limit_mm=LIMIT_MM, alpha=planner.ALPHA, scenarios=len(planner.search.GRID))
    for a, b in combinations(MODES, 2):
        x = np.array([r[a]['max_endpoint_mm'] for r in records])
        y = np.array([r[b]['max_endpoint_mm'] for r in records])
        result['paired'][f'{a}_vs_{b}'].update(
            drift_improvement_mm=float(np.mean(x-y)),
            breaches_prevented=int(((x > LIMIT_MM) & (y <= LIMIT_MM)).sum()),
            breaches_added=int(((x <= LIMIT_MM) & (y > LIMIT_MM)).sum()))
    return result


def evaluate(src, weights_path, split):
    return base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                         baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=planner.load_models,
                         trial=_trial, summarize=_summarize)


def evaluate_both(root, weights_path):
    cohorts = {s: evaluate(Path(root)/s, weights_path, s) for s in ('low', 'high')}
    return base._combine(cohorts, summarize=_summarize, digest_key='v22_sha256', splits=SPLITS)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split))
    print(json.dumps(out, indent=2, allow_nan=False))
