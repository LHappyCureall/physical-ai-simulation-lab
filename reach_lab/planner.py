"""V35 contact-access search and V36 learned action ranking.

New policies share the V34 probe and physical verifier. Search from the
freshly observed pose, branch on feasible first contacts, then cast new
rays from each forecast before committing to the first control.
"""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from coupled_lab import planner as beam
from fidelity_lab import planner as prior
from fidelity_lab.native import Verifier
from . import contact, residual, value
from .robot import MODES, V33_WEIGHTS


def load_models(path):
    models = prior.load_models(V33_WEIGHTS)
    models[2].update(critic=value.load(path),
                     residual=residual.load(Path(path).parent.parent/'residual/weights.npz'))
    return models


def warmup(models, inferred, gpu=True):
    cache = models[2]
    if gpu:
        return prior.warmup(models, inferred)
    start = perf_counter()
    cache['engine'] = Verifier(V33_WEIGHTS)
    return dict(verifier_ms=(perf_counter()-start)*1000.)


def _sum(stats, add):
    for key, x in add.items():
        a = stats.get(key, 0)
        stats[key] = max(a, x) if key == 'peak_residual' else a+x


def _diverse(actions, cost, n, strength):
    """Greedy minimum with a diminishing preference for dissimilar first strokes."""
    ids = []
    d = np.full(len(cost), .12)
    x = actions[:, 0]*np.array([.55, .55, 1., 1., .04])
    for _ in range(min(len(cost), n)):
        score = cost-strength*d
        score[ids] = np.inf
        best = int(score.argmin())
        d = np.minimum(d, np.linalg.norm(x-x[best], axis=1))
        ids.append(best)
    return ids


def _goal_depth(poses, goal, layout):
    """Minimum separation deficit at the goal for the predicted attitudes.

    SAT in XY for each target-neighbor tile pair. A positive depth denotes
    overlap if the target were translated to the goal without further turn.
    Rotation and displacement of both neighbors are included.
    """
    r = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(-1, 3, 3, 3)
    a = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    c, s = np.cos(a), np.sin(a)
    axes = np.stack((c, s, -s, c), axis=-1).reshape(-1, 3, 2, 2)
    target = goal+layout[0]@axes[:, 0]
    worst = np.zeros(len(poses))
    for j in (1, 2):
        other = poses[:, j, None, :2]+layout[j]@axes[:, j]
        normals = np.concatenate((axes[:, 0], axes[:, j]), axis=1)
        cosine = np.abs(axes[:, 0]@axes[:, j].transpose(0, 2, 1))
        extent = .013*(1.+cosine[:, 0].sum(1))
        delta = target[:, :, None]-other[:, None]
        largest = np.abs(np.einsum('btka,bja->btkj', delta, normals)).max(axis=-1)
        worst = np.maximum(worst, extent-largest.min(axis=(1, 2)))
    return worst


def _routes(poses, obs, goal):
    avenue = goal-obs[0, :2]
    normal = np.array([-avenue[1], avenue[0]])/max(1.e-9, np.linalg.norm(avenue))
    j = 1+np.argmin(np.linalg.norm(obs[1:, :2]-goal, axis=1))
    away = -np.sign((obs[j, :2]-goal)@normal)
    return away*((poses[:, 0, :2]-obs[0, :2])@normal)


def _terminal_cost(paths, origin, goal):
    miss = np.linalg.norm(paths[:, :, -1, 0, :2]-goal, axis=-1)
    peak = np.linalg.norm(paths[:, :, :, 1:, :2]-origin[None, None, None, 1:, :2],
                          axis=-1).max(axis=(2, 3))
    # Reserve margin inside both target and neighbor tolerances. Once
    # inside the target circle, prefer protecting the neighbor to centering.
    joint = np.clip((.014-miss)/.008, 0., 1.)*np.clip((.024-peak)/.008, 0., 1.)
    penalty = (.22*miss+.78*np.maximum(miss-.007, 0.)
               +.95*np.maximum(0., peak-.017)+.018*(1.-joint))
    weights = beam.PROB if paths.shape[1] == 5 else np.ones(1)
    return penalty@weights+.25*np.maximum(0., peak.max(axis=1)-.020)


def _adjust(q, risk, mode):
    return (-.013*q if mode != 'reach' else np.zeros_like(q))+(.009*risk if mode == 'full' else 0.)


def _refine(geometry, commands, pose, goal, away):
    """Try centering, a clearance offset and earlier release per leader."""
    base = np.repeat(commands, 4, axis=0)
    shift = np.clip(goal-pose[:, 0, :2], -.018, .018)
    u = commands[:, 2:4]-commands[:, :2]
    d = u/np.linalg.norm(u, axis=-1, keepdims=True)
    n = np.stack((-d[:, 1], d[:, 0]), axis=1)
    base[::4, 2:4] += shift
    base[1::4, 2:4] += shift+.007*away
    base[1::4, :2] -= .005*n*np.sign((shift*n).sum(1, keepdims=True))
    base[2::4, 2:4] -= .004*d
    base[3::4, 2:4] -= .008*d
    return base[contact.screen(geometry, base)]


def search(observed, goal, remaining, cache, inferred, mode, origin, points):
    geometry = contact.frame(observed, inferred)
    commands = contact.proposals(observed, goal, geometry, remaining)
    if remaining == 1 and cache.get('continuation') is not None:
        follow = cache['continuation'][None]
        if contact.screen(geometry, follow)[0]:
            commands = np.concatenate((follow, commands))
    if not len(commands):
        return None
    stats = {}

    def predict(queues, materials):
        raw, counts = cache['engine'].predict(observed, queues, inferred, materials)
        _sum(stats, counts)
        return residual.correct(cache['residual'], observed, origin, goal, queues, raw)

    def critic(queues, paths):
        return value.infer(cache['critic'], observed, origin, goal, remaining, queues, paths)

    first = commands[:, None]
    first_paths = predict(first, points[:1])
    middle = first_paths[:, 0, 0]
    base_dist = np.linalg.norm(goal-observed[0, :2])
    branching = []
    if remaining == 2:
        # The first action should make a second contact possible without
        # using up the disturbance allowance. Reserve different approaches.
        dist = np.linalg.norm(middle[:, 0, :2]-goal, axis=1)
        drift = np.linalg.norm(middle[:, 1:, :2]-origin[None, 1:, :2], axis=2).max(1)
        bend = _routes(middle, observed, goal)
        depth = _goal_depth(middle, goal, inferred)
        priority = (.45*abs(dist-.42*base_dist)+1.4*np.maximum(0., drift-.008)
                    +.65*depth+.24*abs(bend-.012)+_adjust(*critic(first, first_paths), mode))
        parents = _diverse(first, priority, 7, .25)
        # Preserve a bypass if the nominal leaders all approach head-on.
        if not (bend[parents] > .012).any() and (bend > .012).any():
            parents[-1] = int(np.argmin(np.where(bend > .012, priority, np.inf)))
        for j in parents:
            geom = contact.frame(middle[j], inferred)
            options = contact.continuations(middle[j], goal, geom)
            for option in options:
                branching.append([commands[j], option])
    if branching:
        queues = np.asarray(branching)
        rough = predict(queues, points[:1])
    else:
        queues, rough = first, first_paths
        if remaining == 1:
            rank = _terminal_cost(rough, origin, goal)+_adjust(*critic(queues, rough), mode)
            leaders = _diverse(queues, rank, 10, .10)
            extra = _refine(geometry, commands[leaders], middle[leaders], goal,
                            contact.away_from_neighbor(observed, goal))
            if len(extra):
                queues = np.concatenate((queues, extra[:, None]))
                rough = np.concatenate((rough, predict(extra[:, None], points[:1])))
    q, risk = critic(queues, rough)
    screen = _terminal_cost(rough, origin, goal)+_adjust(q, risk, mode)
    kept = _diverse(queues, screen, 6, .065)
    finals = queues[kept]
    paths = predict(finals, points)
    q, risk = critic(finals, paths)
    objective = _terminal_cost(paths, origin, goal)+_adjust(q, risk, mode)
    if not np.isfinite(objective).all():
        raise RuntimeError('Nonfinite decision cost')
    i = int(objective.argmin())
    shift = paths[i, :, 0, 0, :2]-paths[i, 0, 0, 0, :2]
    sigma = np.sqrt((shift**2).sum(-1)@beam.PROB)
    bend = _routes(paths[:, 0, 0], observed, goal)
    route = ['detour' if len(seq) == 2 and b > .010 else 'direct' for seq, b in zip(finals, bend)]
    trace = dict(queues=finals.tolist(), paths=paths.tolist(), selected=i,
                 primitive=[contact.primitive(seq[0]) for seq in finals], route=route,
                 objective_m=objective.tolist(), q=q.tolist(), risk=risk.tolist(), solver=stats,
                 first_choices=len(commands), continuations=len(branching), screened=len(queues),
                 side_options=sum(contact.primitive(c) == 'side' for c in commands),
                 nominal_hits=int(((np.linalg.norm(rough[:, 0, -1, 0, :2]-goal, axis=1) <= .010)
                                   & (np.linalg.norm(rough[:, 0, :, 1:, :2]-origin[1:, :2],
                                                     axis=-1).max((1, 2)) <= .020)).sum()))
    return dict(commands=finals[i].tolist(), predicted=paths[i, 0].tolist(),
                evaluated=stats['ticks']//60, cost_m=float(objective[i]),
                sigma_mm=float(1000*sigma), reach=trace)


def plan(observed, goal, remaining, models, inferred, mode, history):
    if mode not in MODES or remaining not in (1, 2, 3) or len(history) != 3-remaining:
        raise ValueError('Unexpected V36 decision')
    if mode == 'v34':
        return prior.plan(observed, goal, remaining, models, inferred, 'full', history)
    cache = models[2]
    if not history:
        cache['continuation'] = None
        return prior.fast.plan(observed, goal, remaining, models, inferred, 'full', history)
    z, posterior = beam.update(history, inferred, models[0][0][0])
    mass, mu = beam.CENTER+z[0, 0, :2]*beam.WIDTH
    props = dict(estimated_mass=float(mass), estimated_friction=float(mu), hypotheses=posterior.tolist())
    origin = history[0][0]
    if np.linalg.norm(observed[0, :2]-goal) <= .0095:
        return dict(commands=[], reason='within goal tolerance', **props)
    result = search(observed, goal, remaining, cache, inferred, mode, origin, beam._points(z, posterior))
    if result is None:
        return dict(commands=[], reason='no reachable target-first stroke', **props)
    cache['continuation'] = np.array(result['commands'][1]) if len(result['commands']) == 2 else None
    return dict(**result, **props)
