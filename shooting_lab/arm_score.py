"""V32 RGB-D replay and objective audit.

By default check the recorded proposals, scenario forecasts and optimizer
diagnostics without running CUDA. --gpu also regenerates the search itself.
"""
from argparse import ArgumentParser
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from adjoint_lab import arm_score as v30
from coupled_lab import arm_score as v28, planner as search
from object_lab.arm_score import _calibration
from spatial_lab import arm_score as base
from .robot import MODES, SPLITS, V22_WEIGHTS, V23_WEIGHTS, V29_WEIGHTS, arm_layout, robot


DEADLINE_MS = 200.
_FLAGS = ('warm_start', 'preconditioned', 'calibrated')
_INDICES = ('iterations', 'initial_index')
_FLOATS = ('continuity_mm', 'radius_mm', 'gain_mm')


def _valid(queues):
    x, y, u, v, dt = np.moveaxis(queues, -1, 0)
    eps = 1.e-6
    return bool(((x >= .30-eps) & (u <= .643+eps) & (u-x >= .035-eps)
                 & (abs(y) <= .115+eps) & (abs(v) <= .115+eps) & (abs(y-v) <= .030+eps)
                 & (dt >= .34-eps) & (dt <= .46+eps)).all())


def _radius(observed, first, q90):
    """Reconstruct the conformal scale in mm from the next stroke alone."""
    if not np.isfinite(q90) or q90 < 0:
        raise ValueError('Invalid fitted radius multiplier')
    xy = first[..., :2]*1000.
    target = xy[:, :, 0]
    spread = np.square(target-target[:, :1]).sum(-1) @ search.PROB
    motion = np.linalg.norm(target[:, 0]-1000.*observed[0, :2], axis=-1)
    drift = np.linalg.norm(xy[:, :, 1:]-1000.*observed[1:, :2], axis=-1).max((1, 2))
    return q90*np.sqrt(9.+spread+(.06*motion)**2+(.20*drift)**2)


def _objective(detail, mode, queues, joint, previous):
    """Only Full uses the calibrated radius in the ranking."""
    if mode == 'joint':
        if detail is not None:
            raise ValueError('Unexpected shooting record for Joint')
        return joint
    if not isinstance(detail, dict) or set(detail) != set(_FLAGS+_INDICES+_FLOATS):
        raise ValueError('Missing or malformed shooting trace')
    if (any(type(detail[k]) is not bool for k in _FLAGS)
            or any(type(detail[k]) is not int for k in _INDICES)
            or detail['iterations'] <= 0 or not 0 <= detail['initial_index'] < len(queues)
            or detail['calibrated'] != (mode == 'full')
            or detail['preconditioned'] != (mode in ('pre', 'full'))):
        raise ValueError('Invalid shooting configuration')
    if detail['warm_start'] and (mode == 'cold' or not previous or len(previous) < 2
                                 or not _valid(np.asarray(previous[1:]))):
        raise ValueError('Warm start lacks a feasible previous continuation')
    radius = v30._array(detail['radius_mm'], (len(queues),))
    gap = v30._array(detail['continuity_mm'], (2,))
    if (radius < 0).any() or (gap < 0).any() or not _valid(queues):
        raise ValueError('Invalid radius, continuity error or stroke')
    objective = joint+.00035*radius if mode == 'full' else joint
    gain = 1000.*(objective[detail['initial_index']]-objective.min())
    np.testing.assert_allclose(v30._array(detail['gain_mm'], ()), gain, atol=1.e-6)
    return objective


def _from_paths(record, observed, goal, remaining, models, inferred, mode, history, previous):
    if not history or mode == 'joint':
        result = v30._from_paths(record, observed, goal, remaining, models, inferred, 'gpu', history)
        if 'coupled' in result:
            log = result['coupled']
            log['objective_m'] = log['joint_m']
        return result
    z, posterior = search.update(history, inferred, models[0][0][0])
    mass, friction = search.CENTER+z[0, 0, :2]*search.WIDTH
    props = dict(estimated_mass=float(mass), estimated_friction=float(friction), hypotheses=posterior.tolist())
    if np.linalg.norm(observed[0, :2]-goal) < .007 or observed[0, 0]+.008 > goal[0]:
        return dict(commands=[], reason='within tolerance or below minimum forward stroke', **props)
    if not len(search._commands(observed, goal, remaining)):
        return dict(commands=[], reason='outside workspace', **props)
    trace = record['coupled']
    queues = v30._array(trace['queues'])
    if queues.ndim != 3 or queues.shape[1:] != (remaining, 5) or len(queues) == 0:
        raise ValueError('Invalid action queue shape')
    paths = v30._array(trace['paths'], (len(queues), len(search.PROB), remaining, len(inferred), 7))
    np.testing.assert_allclose(np.linalg.norm(paths[..., 3:], axis=-1), 1., atol=1.e-4)
    costs = search._costs(paths, history[0][0], goal, inferred)
    detail = record['shooting']
    expected_radius = _radius(observed, paths[:, :, 0], models[2]['q90'])
    np.testing.assert_allclose(detail['radius_mm'], expected_radius, rtol=1.e-5, atol=1.e-4)
    objective = _objective(detail, mode, queues, costs['joint_m'], previous)
    selected = int(objective.argmin())
    points = search._points(z, posterior)
    delta = paths[selected, :, 0, 0, :2]-paths[selected, 0, 0, 0, :2]
    sigma = np.sqrt(np.sum(delta**2, axis=-1) @ search.PROB)
    log = dict(mode='joint', selected=selected, target_index=int(costs['target_m'].argmin()),
               objective_m=objective.tolist(), points=points[:, 0, :2].tolist(),
               queues=queues.tolist(), paths=paths.tolist(), selected_paths=paths[selected].tolist(),
               **{k: v.tolist() for k, v in costs.items()})
    return dict(commands=queues[selected].tolist(), predicted=paths[selected, 0].tolist(),
                evaluated=len(queues)*remaining*len(points), cost_m=float(objective[selected]),
                sigma_mm=float(1000*sigma), coupled=log, shooting=detail, **props)


def _check_plan(record, replay):
    # V28 evaluates the minimum of mode+'_m'. Preserve joint_m and point it
    # at the actual ranking criterion, including the calibrated term in Full.
    def objective(plan):
        if 'coupled' not in plan:
            return plan
        if plan['coupled']['mode'] != 'joint':
            raise ValueError('Wrong V32 criterion')
        return dict(plan, coupled=dict(plan['coupled'], mode='objective'))

    if 'optimization' in record or ('shooting' in record) != ('shooting' in replay):
        raise ValueError('Unexpected optimizer trace')
    v28._check_plan(objective(record), objective(replay))


def _compare_full(record, replay):
    v30._compare_full(record, replay)
    a, b = record.get('shooting'), replay.get('shooting')
    if a is None and b is None:
        return
    if (not isinstance(a, dict) or not isinstance(b, dict) or a.keys() != b.keys()
            or any(a[key] != b[key] for key in _FLAGS+_INDICES)):
        raise ValueError('Optimizer replay differs from capture')
    for key in _FLOATS:
        x = v30._array(a[key])
        np.testing.assert_allclose(x, v30._array(b[key], x.shape), rtol=1.e-4, atol=.01)


def _seeds(plan, observed, goal, previous):
    """Verify the original shooting queues against the causal camera history on CPU."""
    from .shoot import N, STEPS, seeds
    detail, trace = plan['shooting'], plan['coupled']
    queues = np.asarray(trace['queues'])
    horizon = queues.shape[1]
    if (len(queues) != 2*N or detail['iterations'] != STEPS
            or detail['initial_index'] != int(np.argmin(trace['objective_m'][:N]))):
        raise ValueError('Incorrect number of queues, steps or initial winner')
    if horizon == 1 and np.any(np.asarray(detail['continuity_mm']) != 0.):
        raise ValueError('Single-stroke plans have no intermediate continuity constraint')
    pending = None
    if detail['warm_start']:
        pending = previous['commands'][1], previous['predicted'][0][0][1]
    # The second command is re-anchored to the predicted central endpoint.
    # Only the first stroke can be checked from the observation alone.
    end, offset, side, duration = seeds(observed, goal, horizon, pending)[0].T
    x, y = observed[0, :2]
    begin = np.clip(x-.086, .30, .608)
    np.testing.assert_allclose(queues[:, 0, 0], begin, atol=1.e-6, rtol=0.)
    y0 = np.clip(y+offset, -.115, .115)
    y1 = np.clip(y0+side, -.115, .115)
    finish = np.clip(x+end, begin+.035, .643)
    expected = np.column_stack((np.full(N, begin), y0, finish, y1, duration))
    np.testing.assert_allclose(queues[:N, 0], expected, atol=1.e-6, rtol=0.)


def _replay(*args, plans, gpu):
    previous = None

    def decide(observed, goal, remaining, models, inferred, mode, history):
        nonlocal previous
        record = plans[len(history)]
        inputs = (observed, goal, remaining, models, inferred, mode, history)
        rebuilt = _from_paths(record, *inputs, previous['commands'] if previous else None)
        if 'shooting' in rebuilt:
            if rebuilt['shooting']['warm_start'] != (previous is not None and mode != 'cold'):
                raise ValueError('Warm start does not match the available continuation')
            _seeds(rebuilt, observed, goal, previous)
        if gpu:
            from . import planner
            # Include the shared probe to reset the solver cache each trial.
            _compare_full(record, planner.plan(*inputs))
        previous = rebuilt if 'coupled' in rebuilt else None
        return rebuilt

    return base._replay(*args, modes=MODES, planner=decide)


def _stroke(sensor, decision, z, k):
    v28._stroke(sensor, decision, z, k)
    if 'coupled' not in decision:
        return
    a = decision['coupled']
    selected = a['selected']
    sensor['planning_ms'] = decision['planning_ms']
    if 'shooting' in decision:
        opt = decision['shooting']
        joint = int(np.argmin(a['joint_m']))
        sensor['shooting'] = dict(
            **{key: opt[key] for key in _FLAGS+_INDICES+('continuity_mm', 'gain_mm')},
            radius_mm=opt['radius_mm'][selected], changed_vs_joint=joint != selected,
            changed_push_vs_joint=not base._match(a['queues'][joint][0], decision['commands'][0]))


def _trial(src, split, i, mode, *args, gpu=False):
    plans = base._load(src/f'{mode}-{i:03d}.json')['plans']

    def replay(*inputs):
        return _replay(*inputs, plans=plans, gpu=gpu)

    result, actions, errors = base._trial(src, split, i, mode, *args, replay=replay,
                                         check_plan=_check_plan, stroke=_stroke)
    result.update(planning_ms=[p['planning_ms'] for p in plans], screen=[], source_split=split,
                  max_endpoint_mm=max((s['neighbor_endpoint_mm'] for s in result['sensors']), default=0.),
                  peak_mm=max((s['neighbor_peak_mm'] for s in result['sensors']), default=0.))
    return result, actions, errors


def _timing(sensors):
    ms = [s['planning_ms'] for s in sensors]
    hits = sum(t <= DEADLINE_MS for t in ms)
    return dict(**v28._timing(ms), within_200_ms=hits, fraction_200_ms=hits/len(ms) if ms else None)


def _mode_summary(rows):
    result = v28._mode_summary(rows)
    searches, first, warm, seen = [], [], [], set()
    groups = {1: [], 2: []}
    for row in rows:
        for stroke in row['sensors']:
            if 'coupled' not in stroke:
                continue
            h = stroke['coupled']['horizon']
            key = (row['source_split'], h)
            searches.append(stroke)
            (warm if key in seen else first).append(stroke)
            groups[h].append(stroke)
            seen.add(key)
    result.update(search_timing=_timing(searches), first_search_timing=_timing(first),
                  warm_search_timing=_timing(warm), by_horizon={str(h): _timing(g) for h, g in groups.items()},
                  calibration_by_horizon={str(h): _calibration(g) for h, g in groups.items()})
    checked = [s for s in searches if 'shooting' in s]
    opt = [s['shooting'] for s in checked]
    continuity = [s['shooting']['continuity_mm'] for s in checked if s['coupled']['horizon'] == 2]
    n = len(opt)
    covered = sum(s['predicted_target_xy_mm'] <= s['shooting']['radius_mm'] for s in checked)
    result['shooting'] = dict(
        searches=n, warm_starts=sum(d['warm_start'] for d in opt),
        changed_vs_joint=sum(d['changed_vs_joint'] for d in opt),
        changed_push_vs_joint=sum(d['changed_push_vs_joint'] for d in opt),
        mean_gain_mm=float(np.mean([d['gain_mm'] for d in opt])) if n else None,
        continuity_searches=len(continuity),
        mean_continuity_mm=np.mean(continuity, 0).tolist() if continuity else None,
        mean_radius_mm=float(np.mean([d['radius_mm'] for d in opt])) if n else None,
        covered=covered, coverage=covered/n if n else None)
    return result


def _summarize(split, digest, scan_sha, scan_stats, records, vision):
    result = base._summarize(split, digest, scan_sha, scan_stats, records, vision,
                             modes=MODES, summary=_mode_summary)
    limit = v28.v26.LIMIT_MM
    result.update(deadline_ms=DEADLINE_MS, limit_mm=limit, alpha=search.legacy.ALPHA, scenarios=len(search.PROB))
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
    meta = base._load(Path(src)/'manifest.json')
    references = {k: hashlib.sha256(p.read_bytes()).hexdigest()
                  for k, p in (('v23_sha256', V23_WEIGHTS), ('v29_sha256', V29_WEIGHTS))}
    if any(meta[k] != sha for k, sha in references.items()):
        raise ValueError('A prior checkpoint differs from the one used for capture')
    setup = {k: meta[k] for k in ('model_load_ms', 'warmup_ms', 'setup_ms')}
    if not isinstance(setup['setup_ms'], dict) or not setup['setup_ms']:
        raise ValueError('Missing CUDA graph preparation timings')
    for t in [setup['model_load_ms'], setup['warmup_ms'], *setup['setup_ms'].values()]:
        if type(t) not in (int, float) or t < 0 or not np.isfinite(t):
            raise ValueError('Invalid setup timing')
    ready = False

    def load(path):
        # CPU checks need the shared probe, posterior and saved quantile only.
        with np.load(path, allow_pickle=False) as archive:
            q90 = float(v30._array(archive['_q90'], ()))
        if q90 < 0.:
            raise ValueError('Invalid conformal multiplier')
        if not gpu:
            return *search.load_models(V29_WEIGHTS), dict(q90=q90)
        from . import planner
        models = planner.load_models(path)
        np.testing.assert_allclose(models[2]['q90'], q90)
        return models

    def trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest):
        nonlocal ready
        if gpu and not ready:
            from . import planner
            planner.warmup(models, inferred)
            ready = True
        return _trial(folder, key, i, mode, initial, goal, models, K, T, inferred, props, manifest, gpu=gpu)

    scores = base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                           baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=load,
                           trial=trial, summarize=_summarize)
    scores.update(**references, setup=setup)
    return scores


def combine(cohorts):
    """Pool independently checked splits. The verification backend does not alter scores."""
    keys = ('v23_sha256', 'v29_sha256')
    if set(cohorts) != {'low', 'high'} or any(cohorts['low'][k] != cohorts['high'][k] for k in keys):
        raise ValueError('Expected both cohorts with identical archived weights')
    result = base._combine(cohorts, summarize=_summarize, digest_key='v22_sha256', splits=SPLITS)
    result.update({k: cohorts['low'][k] for k in keys})
    return result


def evaluate_both(root, weights_path, gpu=False):
    return combine({s: evaluate(Path(root)/s, weights_path, s, gpu=gpu) for s in ('low', 'high')})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    parser.add_argument('--gpu', action='store_true', help='Regenerate all searches, including shooting iterations, on CUDA')
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights, args.gpu) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split, args.gpu))
    print(json.dumps(out, indent=2, allow_nan=False))
