"""Online MPC for the V32 paired RGB-D benchmark."""
from time import perf_counter
import numpy as np

from adjoint_lab import planner as baseline
from coupled_lab import planner as beam
from .robot import MODES, V29_WEIGHTS


def load_models(path):
    old, v29, cache = baseline.load_models(V29_WEIGHTS)
    with np.load(path, allow_pickle=False) as f:
        cache.update(weights=dict(f), q90=float(f['_q90']), pending=None)
    return old, v29, cache


def warmup(models, inferred):
    from .shoot import build
    cold = baseline.warmup(models, inferred)
    cache = models[2]
    t = perf_counter()
    cache['graphs'] = build(cache['weights'])
    return dict(**cold, shooting_ms=(perf_counter()-t)*1000.)


def plan(observed, goal, remaining, models, inferred, mode, history):
    if (mode not in MODES or not np.isfinite(observed).all()
            or remaining not in (1, 2, 3) or len(history) != 3-remaining):
        raise ValueError('Invalid V32 observation, policy or history')
    old, _, cache = models
    if not history:
        cache['pending'] = None
    if not history or mode == 'joint':
        out = baseline.plan(observed, goal, remaining, models, inferred, 'gpu', history)
        if 'coupled' in out:
            out['coupled']['objective_m'] = out['coupled']['joint_m']
        return out
    import torch
    from .shoot import N, STEPS
    from .surrogate import radius_features
    z, posterior = beam.update(history, inferred, old[0][0])
    mass, friction = beam.CENTER+z[0, 0, :2]*beam.WIDTH
    props = dict(estimated_mass=float(mass), estimated_friction=float(friction), hypotheses=posterior.tolist())
    if np.linalg.norm(observed[0, :2]-goal) < .007 or observed[0, 0]+.008 > goal[0]:
        return dict(commands=[], reason='within tolerance or below minimum forward stroke', **props)
    if not len(beam._commands(observed, goal, remaining)):
        return dict(commands=[], reason='outside workspace', **props)
    points = beam._points(z, posterior)
    origin = history[0][0]
    prev = cache['pending'] if mode != 'cold' and remaining == 1 else None
    pre = mode in ('pre', 'full')
    if 'graphs' not in cache:
        warmup(models, inferred)
    queues, paths, gaps = cache['graphs'][remaining].search(
        observed, origin, goal, inferred, points, prev, pre)
    torch.cuda.synchronize()
    radius = cache['q90']*radius_features(paths[:, :, 0], observed[None])
    costs = beam._costs(paths, origin, goal, inferred)
    objective = costs['joint_m']+(.00035*radius if mode == 'full' else 0.)
    pick, start = int(objective.argmin()), int(objective[:N].argmin())
    cache['pending'] = ((queues[pick, 1].copy(), paths[pick, 0, 0, 0, 1]) if remaining == 2 else None)
    detail = dict(warm_start=prev is not None, preconditioned=pre, calibrated=mode == 'full',
                  iterations=STEPS, initial_index=start, continuity_mm=gaps.tolist(),
                  radius_mm=radius.tolist(), gain_mm=float(1000*(objective[start]-objective[pick])))
    delta = paths[pick, :, 0, 0, :2]-paths[pick, 0, 0, 0, :2]
    rms = np.sqrt(np.sum(delta**2, axis=-1) @ beam.PROB)
    log = dict(mode='joint', selected=pick, target_index=int(costs['target_m'].argmin()),
               points=points[:, 0, :2].tolist(), queues=queues.tolist(), paths=paths.tolist(),
               objective_m=objective.tolist(), selected_paths=paths[pick].tolist(),
               **{k: v.tolist() for k, v in costs.items()})
    return dict(commands=queues[pick].tolist(), predicted=paths[pick, 0].tolist(),
                cost_m=float(objective[pick]), evaluated=int(len(queues)*remaining*len(points)),
                sigma_mm=float(1000*rms), coupled=log, shooting=detail, **props)
