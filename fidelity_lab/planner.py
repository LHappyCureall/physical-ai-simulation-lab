"""Two-stage Franka MPC. Screen in parallel on CUDA, verify on CPU."""
from time import perf_counter

import numpy as np

from coupled_lab import planner as beam
from shooting_lab import planner as fast
from .robot import MODES, V32_WEIGHTS


def load_models(path):
    models = fast.load_models(V32_WEIGHTS)
    models[2].update(checkpoint=path, previous=None)
    return models


def warmup(models, inferred):
    from .native import Verifier
    from shooting_lab.shoot import build
    cache = models[2]
    start = perf_counter()
    cache['graphs'] = build(cache['weights'])
    ready = perf_counter()
    cache['engine'] = Verifier(cache['checkpoint'])
    s = np.zeros((3, 7))
    s[:, 0] = [.43, .51, .62]
    s[:, 2], s[:, 6] = .1161, 1.
    queues = np.tile([.344, 0., .45, 0., .46], (6, 1, 1))
    cache['engine'].predict(s, queues, inferred, np.zeros((5, 3, 8)))
    return dict(shooting_ms=(ready-start)*1000., verifier_ms=(perf_counter()-ready)*1000.)


def shortlist(proposal):
    """Include both objective leaders and diversify first-stroke geometry."""
    log = proposal['coupled']
    queues = np.asarray(log['queues'])
    objectives = np.asarray(log['objective_m'])
    target, risk = np.asarray(log['target_m']), np.asarray(log['cvar_m'])
    ids = list(dict.fromkeys([log['selected'], log['target_index'],
                              int(np.argmin(target+4*risk)), proposal['shooting']['initial_index']]))
    # Distances in equivalent metres. A different follow-up is less valuable
    # than a different prefix since we re-observe before the second stroke.
    u = queues*np.array([.2, 1., 1., 1., .06])
    u[:, 1:] *= .25
    while len(ids) < 6:
        d2 = ((u[:, None]-u[ids])**2).sum(axis=(2, 3)).min(axis=1)
        score = objectives-.72*np.sqrt(d2)
        score[ids] = np.inf
        ids.append(int(score.argmin()))
    return ids


def innovation(observed, previous):
    """Apply only the last completed reviewed stroke's RGB-D innovation."""
    if not previous or 'review' not in previous:
        return np.zeros((3, 2))
    expected = np.asarray(previous['predicted'])[0, :, :2]
    delta = observed[:, :2]-expected
    # Reject likely losses of association. Shrink noisy single-frame changes.
    length = np.linalg.norm(delta, axis=-1, keepdims=True)
    gain = np.minimum(.45, np.array([[.006], [.004], [.004]])/np.maximum(length, 1.e-9))
    return np.where(length <= .040, delta*gain, 0.)


def rerank(proposal, observed, goal, history, inferred, mode, previous, raw, solver):
    ids = shortlist(proposal)
    log = proposal['coupled']
    queues = np.asarray(log['queues'])[ids]
    paths = raw.copy()
    bias = innovation(observed, previous) if mode == 'full' else np.zeros((3, 2))
    paths[..., :2] += bias
    costs = beam._costs(paths, history[0][0], goal, inferred)
    # Continuous joint success proxy near the evaluation tolerances. Retain
    # the original CVaR soft limit even when no candidate is feasible.
    miss = np.linalg.norm(paths[:, :, -1, 0, :2]-goal, axis=-1)
    target = np.clip((.016-miss)/.012, 0., 1.)
    quiet = np.clip((.026-costs['drift_m'])/.012, 0., 1.)
    objective = costs['joint_m']+.009*(1.-(target*quiet)@beam.PROB)
    pick = int(objective.argmin())
    dx = paths[pick, :, 0, 0, :2]-paths[pick, 0, 0, 0, :2]
    sigma = np.sqrt((dx**2).sum(-1)@beam.PROB)
    coupled = dict(mode='joint', selected=pick, target_index=int(costs['target_m'].argmin()),
                   points=log['points'], queues=queues.tolist(), paths=paths.tolist(),
                   selected_paths=paths[pick].tolist(), objective_m=objective.tolist(),
                   **{k: value.tolist() for k, value in costs.items()})
    review = dict(proposal=proposal, ids=ids, raw=raw.tolist(), solver=solver, bias_mm=(1000*bias).tolist())
    props = {k: proposal[k] for k in ('estimated_mass', 'estimated_friction', 'hypotheses')}
    return dict(commands=queues[pick].tolist(), predicted=paths[pick, 0].tolist(), coupled=coupled,
                cost_m=float(objective[pick]), evaluated=int(np.prod(paths.shape[:3])),
                sigma_mm=float(1000*sigma), review=review, **props)


def plan(observed, goal, remaining, models, inferred, mode, history):
    if mode not in MODES:
        raise ValueError(mode)
    cache = models[2]
    if not history:
        cache['previous'] = None
    if 'graphs' not in cache:
        warmup(models, inferred)
    proposal = fast.plan(observed, goal, remaining, models, inferred, 'full', history)
    if mode == 'fast' or 'coupled' not in proposal:
        return proposal
    ids = shortlist(proposal)
    queues = np.asarray(proposal['coupled']['queues'])[ids]
    z, posterior = beam.update(history, inferred, models[0][0][0])
    points = beam._points(z, posterior)
    raw, solver = cache['engine'].predict(observed, queues, inferred, points, adaptive=mode != 'fixed')
    result = rerank(proposal, observed, goal, history, inferred, mode, cache['previous'], raw, solver)
    cache['previous'] = result
    # The GPU warm start must follow the executed branch after reranking.
    cache['pending'] = ((np.array(result['commands'][1]), result['predicted'][0][0][1])
                        if remaining == 2 else None)
    return result
