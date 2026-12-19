"""Audit RGB-D decisions, motion proposals, refinement and the placement objective.

CPU replay regenerates the CPU search. For CUDA arms the default checks the
recorded beam paths and gradient for consistency with the action and scores.
Use --gpu to regenerate even the discarded prefixes and derivatives on CUDA.
"""
from argparse import ArgumentParser
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from coupled_lab import arm_score as v28, planner as search
from spatial_lab import arm_score as base
from .robot import MODES, SPLITS, V22_WEIGHTS, V23_WEIGHTS, arm_layout, robot


def _array(value, shape=None):
    a = np.asarray(value, float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError('Nonfinite or malformed planner array')
    return a


def _optimization(details, queues, joint, winner, refine):
    if not isinstance(details, dict):
        raise ValueError('Missing gradient search record')
    n = details['base_count']
    if type(n) is not int or not 1 <= n <= len(queues):
        raise ValueError('Incorrect number of pre-refinement candidates')
    anchor = int(np.argmin(joint[:n]))
    if type(details['incumbent']) is not int or details['incumbent'] != anchor:
        raise ValueError('Refinement did not start from the leading joint candidate')
    grad = _array(details['gradient'], queues.shape[1:])
    steps, moves = refine(queues[anchor].copy(), grad)
    np.testing.assert_allclose(_array(details['steps'], (len(queues)-n,)), steps, atol=1.e-9)
    np.testing.assert_allclose(queues[n:], np.asarray(moves).reshape(queues[n:].shape), atol=1.e-8)
    if type(details['accepted']) is not bool or details['accepted'] != (winner >= n):
        raise ValueError('Incorrect acceptance flag')
    np.testing.assert_allclose(_array(details['gain_m'], ()), joint[anchor]-joint[winner], atol=1.e-8)
    return n


def _beam(observed, goal, remaining, queues, paths, origin, layout):
    """Regenerate all actions for each retained prefix. The CUDA kernel is not used here."""
    options = search._commands(observed, goal, remaining)
    if queues.shape[1] == 1:
        np.testing.assert_allclose(queues[:, 0], options, atol=1.e-6, rtol=0.)
        if remaining == 2:
            leaders = search._parents(observed, goal, paths[:, :, 0], origin, layout)
            if any(len(search._commands(paths[j, 0, 0], goal, 1, continuation=True)) for j in leaders):
                raise ValueError('Two-stroke queue terminated before feasible continuation')
        return len(options)
    used, k = set(), 0
    while k < len(queues):
        errors = np.max(abs(options-queues[k, 0]), axis=1)
        match = int(errors.argmin())
        if errors[match] > 1.e-6 or match in used or len(used) >= 4:
            raise ValueError('Unknown or repeated beam prefix')
        used.add(match)
        follow = search._commands(paths[k, 0, 0], goal, 1, continuation=True)
        end = k+len(follow)
        if end == k or end > len(queues):
            raise ValueError('Missing continuation')
        np.testing.assert_allclose(queues[k:end, 0], np.repeat(queues[k:k+1, 0], len(follow), 0),
                                   atol=1.e-6, rtol=0.)
        np.testing.assert_allclose(queues[k:end, 1], follow, atol=1.e-6, rtol=0.)
        np.testing.assert_array_equal(paths[k:end, :, 0], np.repeat(paths[k:k+1, :, 0], len(follow), 0))
        k = end
    return len(options)+len(queues)


def _from_paths(record, observed, goal, remaining, models, inferred, mode, history):
    """Recompute motion proposals, posterior, scores and action from archived scenario poses."""
    from . import planner
    if not history:
        return search.plan(observed, goal, remaining, models[:2], inferred, 'joint', history)
    z, posterior = search.update(history, inferred, models[0][0][0])
    mass, friction = search.CENTER+z[0, 0, :2]*search.WIDTH
    props = dict(estimated_mass=float(mass), estimated_friction=float(friction), hypotheses=posterior.tolist())
    if np.linalg.norm(observed[0, :2]-goal) < .007 or observed[0, 0]+.008 > goal[0]:
        return dict(commands=[], reason='within tolerance or below minimum forward stroke', **props)
    if not len(search._commands(observed, goal, remaining)):
        return dict(commands=[], reason='outside workspace', **props)
    trace = record['coupled']
    queues = _array(trace['queues'])
    if (queues.ndim != 3 or queues.shape[-1] != 5 or len(queues) == 0
            or not 1 <= queues.shape[1] <= remaining):
        raise ValueError('Bad command queue dimensions')
    horizon = queues.shape[1]
    paths = _array(trace['paths'], (len(queues), len(search.PROB), horizon, len(inferred), 7))
    np.testing.assert_allclose(np.linalg.norm(paths[..., 3:], axis=-1), 1., atol=1.e-4)
    costs = search._costs(paths, history[0][0], goal, inferred)
    criterion = 'target' if mode == 'target' else 'joint'
    selected = int(costs[criterion+'_m'].argmin())
    count = len(queues)
    if mode == 'adjoint':
        count = _optimization(record.get('optimization'), queues, costs['joint_m'], selected, planner.refine)
    steps = _beam(observed, goal, remaining, queues[:count], paths[:count], history[0][0], inferred)
    evaluations = len(search.PROB)*(steps+horizon*(len(queues)-count))
    points = search._points(z, posterior)
    delta = paths[selected, :, 0, 0, :2]-paths[selected, 0, 0, 0, :2]
    sigma = np.sqrt(np.sum(delta**2, axis=-1) @ search.PROB)
    log = dict(mode=criterion, selected=selected, target_index=int(costs['target_m'].argmin()),
               points=points[:, 0, :2].tolist(), queues=queues.tolist(), paths=paths.tolist(),
               selected_paths=paths[selected].tolist(), **{k: v.tolist() for k, v in costs.items()})
    return dict(commands=queues[selected].tolist(), predicted=paths[selected, 0].tolist(),
                evaluated=evaluations, cost_m=float(costs[criterion+'_m'][selected]),
                sigma_mm=float(1000*sigma), coupled=log, **props)


def _compare_full(record, replay):
    """Require the selected action to agree. Compare pose rotations modulo quaternion sign."""
    base._check_plan(record, replay)
    if ('coupled' in record) != ('coupled' in replay):
        raise ValueError('Replay search missing')
    if 'coupled' not in record:
        return
    original, rerun = record['coupled'], replay['coupled']
    if original.keys() != rerun.keys():
        raise ValueError('Replay search fields differ')
    for key, value in original.items():
        if key in ('mode', 'selected', 'target_index'):
            if value != rerun[key]:
                raise ValueError(f'Search differs on {key}')
        elif key in ('paths', 'selected_paths'):
            x = _array(value)
            errors = base._pose_error(x, _array(rerun[key], x.shape))
            if (errors > [.2, .1]).any():
                raise ValueError('Scenario replay exceeded 0.2 mm or 0.1 degree tolerance')
        else:
            np.testing.assert_allclose(value, rerun[key], rtol=1.e-4, atol=1.e-4)
    if 'optimization' in record:
        a, b = record['optimization'], replay['optimization']
        for key in ('accepted', 'incumbent', 'base_count'):
            if a[key] != b[key]:
                raise ValueError(f'Inconsistent refinement {key}')
        for key in ('gradient', 'steps', 'gain_m'):
            np.testing.assert_allclose(a[key], b[key], rtol=1.e-3, atol=1.e-5)


def _replay(*args, plans, gpu):
    """Use only the current RGB-D observation and the history available at decision time."""
    def decide(observed, goal, remaining, models, inferred, mode, history):
        from . import planner
        record = plans[len(history)]
        inputs = (observed, goal, remaining, models, inferred, mode, history)
        rebuilt = _from_paths(record, *inputs)
        if ('optimization' in record) != (mode == 'adjoint' and 'coupled' in rebuilt):
            raise ValueError('Unexpected optimization metadata')
        if history and (gpu or mode == 'cpu'):
            _compare_full(record, planner.plan(*inputs))
        return rebuilt
    return base._replay(*args, modes=MODES, planner=decide)


def _trial(src, split, i, mode, *args, gpu=False):
    plans = base._load(src/f'{mode}-{i:03d}.json')['plans']

    def replay(*inputs):
        return _replay(*inputs, plans=plans, gpu=gpu)

    result, actions, errors = base._trial(src, split, i, mode, *args, replay=replay,
                                         check_plan=v28._check_plan, stroke=v28._stroke)
    result.update(planning_ms=[p['planning_ms'] for p in plans], screen=[], source_split=split,
                  max_endpoint_mm=max((s['neighbor_endpoint_mm'] for s in result['sensors']), default=0.),
                  peak_mm=max((s['neighbor_peak_mm'] for s in result['sensors']), default=0.))
    for sensor, decision in zip(result['sensors'], plans):
        if 'optimization' in decision:
            detail = decision['optimization']
            choices = decision['coupled']['queues']
            incumbent = choices[detail['incumbent']]
            sensor['optimization'] = dict(
                accepted=detail['accepted'], proposals=len(detail['steps']), gain_mm=1000*detail['gain_m'],
                changed_push=not base._match(incumbent[0], decision['commands'][0]))
    return result, actions, errors


def _mode_summary(rows):
    result = v28._mode_summary(rows)
    first, warm, seen = [], [], set()
    calls = {2: [], 1: []}
    for row in rows:
        for k, ms in enumerate(row['planning_ms'][1:], start=1):
            h = base.BUDGET-k
            key = (row['source_split'], h)
            (warm if key in seen else first).append(ms)
            calls[h].append(ms)
            seen.add(key)
    updates = [s['optimization'] for r in rows for s in r['sensors'] if 'optimization' in s]
    result.update(first_postprobe_timing=v28._timing(first), warm_postprobe_timing=v28._timing(warm),
                  probe_timing=v28._timing([r['planning_ms'][0] for r in rows if r['planning_ms']]),
                  by_horizon={str(h): v28._timing(values) for h, values in calls.items()},
                  optimization=dict(decisions=len(updates), proposals=sum(u['proposals'] for u in updates),
                                    accepted=sum(u['accepted'] for u in updates),
                                    changed_push=sum(u['changed_push'] for u in updates),
                                    gain_mm=float(np.mean([u['gain_mm'] for u in updates])) if updates else None))
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    result = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=MODES, summary=_mode_summary)
    limit = v28.v26.LIMIT_MM
    result.update(limit_mm=limit, alpha=search.legacy.ALPHA, scenarios=len(search.PROB))
    for a, b in combinations(MODES, 2):
        x = np.array([r[a]['max_endpoint_mm'] for r in records])
        y = np.array([r[b]['max_endpoint_mm'] for r in records])
        delta = x-y
        rng = np.random.default_rng(base.SEED)
        ci = np.percentile(rng.choice(delta, (base.BOOTSTRAP, len(delta))).mean(1), [2.5, 97.5])
        result['paired'][f'{a}_vs_{b}'].update(
            drift_improvement_mm=float(delta.mean()), drift_ci95_mm=ci.tolist(),
            breaches_prevented=int(((x > limit) & (y <= limit)).sum()),
            breaches_added=int(((x <= limit) & (y > limit)).sum()))
    return result


def evaluate(src, weights_path, split, gpu=False):
    from . import planner
    meta = base._load(Path(src)/'manifest.json')
    digest = hashlib.sha256(V23_WEIGHTS.read_bytes()).hexdigest()
    if meta['v23_sha256'] != digest:
        raise ValueError('The prior checkpoint differs from the one used for capture')
    setup = {k: meta[k] for k in ('model_load_ms', 'warmup_ms', 'setup_ms')}
    if not {'forward_ms', 'backward_ms'} <= setup['setup_ms'].keys():
        raise ValueError('Missing CUDA graph preparation timings')
    for t in [setup['model_load_ms'], setup['warmup_ms'], *setup['setup_ms'].values()]:
        if type(t) not in (int, float) or t < 0 or not np.isfinite(t):
            raise ValueError('Invalid setup timing')
    ready = False

    def trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest):
        nonlocal ready
        if gpu and not ready:
            planner.warmup(models, inferred)
            ready = True
        return _trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest, gpu=gpu)

    scores = base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                           baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=planner.load_models,
                           trial=trial, summarize=_summarize)
    scores.update(v23_sha256=digest, setup=setup)
    return scores


def combine(cohorts):
    """Pool independently checked splits. The verification backend does not alter scores."""
    if set(cohorts) != {'low', 'high'} or cohorts['low']['v23_sha256'] != cohorts['high']['v23_sha256']:
        raise ValueError('Expected both cohorts with identical archived weights')
    result = base._combine(cohorts, summarize=_summarize, digest_key='v22_sha256', splits=SPLITS)
    result['v23_sha256'] = cohorts['low']['v23_sha256']
    return result


def evaluate_both(root, weights_path, gpu=False):
    return combine({s: evaluate(Path(root)/s, weights_path, s, gpu=gpu) for s in ('low', 'high')})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    parser.add_argument('--gpu', action='store_true', help='Replay CUDA searches and refinement gradients too')
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights, args.gpu) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split, args.gpu))
    print(json.dumps(out, indent=2, allow_nan=False))
