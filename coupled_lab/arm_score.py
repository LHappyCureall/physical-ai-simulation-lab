"""Independent V28 replay, contact evidence, drift and controller timing diagnostics."""
from argparse import ArgumentParser
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from implicit_lab import arm_score as v26, guard_score as screen
from spatial_lab import arm_score as base
from . import planner
from .robot import MODES, SPLITS, V22_WEIGHTS, V23_WEIGHTS, arm_layout, robot


def _check_plan(record, replay):
    screen._check_plan(record, replay)
    ms = record.get('planning_ms')
    if type(ms) not in (int, float) or not np.isfinite(ms) or ms <= 0:
        raise ValueError('Expected a finite positive recorded planning time')
    a, b = record.get('coupled'), replay.get('coupled')
    if a is None and b is None:
        return
    if not isinstance(a, dict) or not isinstance(b, dict) or a.keys() != b.keys():
        raise ValueError('Missing coupled plan')
    exact = ('mode', 'selected', 'target_index')
    for key in exact:
        if type(a[key]) is not type(b[key]) or a[key] != b[key]:
            raise ValueError(f'Inconsistent V28 selection field {key}')
    for key in a.keys()-set(exact):
        x, y = np.asarray(a[key], float), np.asarray(b[key], float)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Invalid V28 plan field {key}')
        if key == 'selected_paths':
            if (base._pose_error(x, y) > [.1, .05]).any():
                raise ValueError('Inconsistent material scenario predictions')
        else:
            np.testing.assert_allclose(x, y, rtol=1.e-4, atol=1.e-5)
    chosen = a['selected']
    costs = np.asarray(a[a['mode']+'_m'])
    if chosen != int(costs.argmin()) or a['target_index'] != int(np.argmin(a['target_m'])):
        raise ValueError('Wrong queue index')
    np.testing.assert_allclose(record['cost_m'], costs[chosen], atol=1.e-10)
    np.testing.assert_allclose(record['commands'], a['queues'][chosen], atol=1.e-10)
    np.testing.assert_allclose(record['predicted'], a['selected_paths'][0], atol=1.e-10)
    # Independently integrate the worst one fifth of the discrete distribution
    # by apportioning the mass of the last atom at the tail boundary.
    drift = np.asarray(a['drift_m'])
    tail = 1.-planner.legacy.ALPHA
    risk = []
    for row in drift:
        value, left = 0., tail
        for displacement, weight in sorted(zip(row, planner.PROB), reverse=True):
            piece = min(left, weight)
            value += piece*displacement
            left -= piece
        risk.append(value/tail)
    np.testing.assert_allclose(a['cvar_m'], risk, atol=1.e-10)
    np.testing.assert_allclose(a['slack_m'], np.maximum(np.array(risk)-planner.legacy.LIMIT, 0.), atol=1.e-10)
    np.testing.assert_allclose(a['probability'], (drift > planner.legacy.LIMIT) @ planner.PROB, atol=1.e-10)


def _replay(*args):
    return base._replay(*args, modes=MODES, planner=planner.plan)


def _stroke(sensor, decision, z, k):
    v26._stroke(sensor, decision, z, k)
    a = decision.get('coupled')
    if a is None:
        return
    i, plain = a['selected'], a['target_index']
    paths = np.asarray(a['selected_paths'])
    # The planner starts from RGB-D poses. Simulator states enter only as scoring labels.
    origin = z['observed'][0, 1:, :2]
    drift = np.linalg.norm(paths[:, :, 1:, :2]-origin, axis=-1).max(-1)
    np.testing.assert_allclose(drift.max(1), a['drift_m'][i], atol=1.e-7)
    distance = np.linalg.norm(paths[:, -1, 0, :2]-z['goal'], axis=-1)
    np.testing.assert_allclose(distance @ planner.PROB, a['target_m'][i], atol=1.e-7)
    dest = np.asarray(a['destinations_m'][i])
    np.testing.assert_allclose(np.linalg.norm(dest-origin, axis=-1), a['shifts_m'][i], atol=1.e-7)
    probability = float((drift[:, 0] > planner.legacy.LIMIT) @ planner.PROB)
    queues = np.asarray(a['queues'])
    sensor['coupled'] = dict(
        candidates=len(queues), evaluations=decision['evaluated'], horizon=queues.shape[1],
        optimized_assignment=a['mode'] == 'joint',
        changed_queue=i != plain, changed_push=not base._match(queues[i, 0], queues[plain, 0]),
        expected_goal_mm=1000*a['target_m'][i], target_only_goal_mm=1000*a['target_m'][plain],
        cvar_mm=1000*a['cvar_m'][i], target_only_cvar_mm=1000*a['cvar_m'][plain],
        slack_mm=1000*a['slack_m'][i], probability=a['probability'][i], next_probability=probability,
        next_cvar_mm=float(1000*planner.legacy._cvar(drift[:, 0], planner.PROB)),
        shifts_mm=(1000*np.asarray(a['shifts_m'][i])).tolist(), destinations_xy_m=dest.tolist())


def _trial(src, split, i, mode, *args):
    result, actions, errors = base._trial(src, split, i, mode, *args, replay=_replay,
                                         check_plan=_check_plan, stroke=_stroke)
    sensors = result['sensors']
    plans = base._load(src/f'{mode}-{i:03d}.json')['plans']
    result['planning_ms'] = [p['planning_ms'] for p in plans]
    result['max_endpoint_mm'] = max((s['neighbor_endpoint_mm'] for s in sensors), default=0.)
    result['peak_mm'] = max((s['neighbor_peak_mm'] for s in sensors), default=0.)
    result['screen'] = [dict(push=k+1, **screen._screen_info(p['screen']))
                        for k, p in enumerate(plans) if 'screen' in p]
    return result, actions, errors


def _timing(values):
    if not len(values):
        return dict(decisions=0, mean_ms=None, median_ms=None, p95_ms=None)
    return dict(decisions=len(values), mean_ms=float(np.mean(values)), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)))


def _mode_summary(rows):
    result = screen._mode_summary(rows)
    result['timing'] = _timing([t for r in rows for t in r['planning_ms']])
    result['postprobe_timing'] = _timing([t for r in rows for t in r['planning_ms'][1:]])
    post = [s for r in rows for s in r['sensors'] if 'coupled' in s]
    choices = [s['coupled'] for s in post]
    counts = {key: sum(a[key] for a in choices)
              for key in ('candidates', 'evaluations', 'changed_queue', 'changed_push')}
    means = {key: float(np.mean([a[key] for a in choices])) if choices else None for key in
             ('expected_goal_mm', 'target_only_goal_mm', 'cvar_mm', 'target_only_cvar_mm',
              'slack_mm', 'probability', 'next_probability', 'next_cvar_mm')}
    hits = np.array([s['neighbor_endpoint_mm'] > v26.LIMIT_MM for s in post])
    probabilities = np.array([a['next_probability'] for a in choices])
    result['coupled'] = dict(
        decisions=len(choices), **counts, **means, with_slack=sum(a['slack_mm'] > 0 for a in choices),
        next_violations=int(hits.sum()),
        next_brier=float(np.mean((probabilities-hits)**2)) if choices else None,
        assignment_used=sum(a['optimized_assignment'] and max(a['shifts_mm']) > 0. for a in choices))
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    scores = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=MODES, summary=_mode_summary)
    scores.update(limit_mm=v26.LIMIT_MM, alpha=planner.legacy.ALPHA, scenarios=len(planner.PROB))
    for a, b in combinations(MODES, 2):
        x = np.array([r[a]['max_endpoint_mm'] for r in records])
        y = np.array([r[b]['max_endpoint_mm'] for r in records])
        delta = x-y
        rng = np.random.default_rng(base.SEED)
        ci = np.percentile(rng.choice(delta, (base.BOOTSTRAP, len(delta))).mean(1), [2.5, 97.5])
        scores['paired'][f'{a}_vs_{b}'].update(
            drift_improvement_mm=float(delta.mean()), drift_ci95_mm=ci.tolist(),
            breaches_prevented=int(((x > v26.LIMIT_MM) & (y <= v26.LIMIT_MM)).sum()),
            breaches_added=int(((x <= v26.LIMIT_MM) & (y > v26.LIMIT_MM)).sum()))
    return scores


def evaluate(src, weights_path, split):
    digest = hashlib.sha256(V23_WEIGHTS.read_bytes()).hexdigest()
    if base._load(Path(src)/'manifest.json')['v23_sha256'] != digest:
        raise ValueError('V23 archive does not match the capture manifest')
    scores = base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                           baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=planner.load_models,
                           trial=_trial, summarize=_summarize)
    scores['v23_sha256'] = digest
    return scores


def combine(cohorts):
    """Pool separately replayed cohorts, checking all three checkpoint hashes."""
    if set(cohorts) != {'low', 'high'}:
        raise ValueError('Expected exactly the low and high cohorts')
    if cohorts['low']['v23_sha256'] != cohorts['high']['v23_sha256']:
        raise ValueError('Mixed V23 references')
    pooled = base._combine(cohorts, summarize=_summarize, digest_key='v22_sha256', splits=SPLITS)
    pooled['v23_sha256'] = cohorts['low']['v23_sha256']
    return pooled


def evaluate_both(root, weights_path):
    return combine({s: evaluate(Path(root)/s, weights_path, s) for s in ('low', 'high')})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split))
    print(json.dumps(out, indent=2, allow_nan=False))
