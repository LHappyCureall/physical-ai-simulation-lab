"""Two-stage contact search followed by within-stroke image feedback."""
import numpy as np

from coupled_lab import planner as beam
from horizon_lab import critic
from horizon_lab.planner import LIMIT, initial, warmup
from horizon_lab.planner import load_models as prior
from reach_lab import contact, residual
from reach_lab import planner as reach
from sequence_lab import actions, planner as v38
from . import correct
from .robot import BUDGET, EVENT, MODEL, UNIFORM


def load_models(path=MODEL):
    models = prior(EVENT)
    models[2].update(hard=correct.load(path), uniform=correct.load(UNIFORM))
    return models


def counterfactual(commands, ends, state, goal, geometry):
    """Vary contact side, yaw lever arm and end travel on the best rejected/near hits.

    The corrected endpoint is only an inverse proposal. The full native
    contact solver evaluates every variant from the current observation.
    """
    away = contact.away_from_neighbor(state, goal)
    q = actions.refine(commands, ends, goal, geometry, away)
    u = commands[:, 2:4]-commands[:, :2]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1.e-8)
    n = np.column_stack((-u[:, 1], u[:, 0]))
    error = goal+.004*away-ends[:, 0, :2]
    across = (error*n).sum(1)
    step = np.clip(across, -.009, .009)
    variants = np.repeat(commands[:, None], 4, 1)
    # Opposite lever arms serve as local counterfactuals even for a zero lateral miss.
    variants[:, :, :2] += n[:, None]*np.array([-.0035, .0035, 0., 0.])[:, None]
    variants[:, :, 2:4] += (n[:, None]*step[:, None, None]*np.array([.6, .6, 1., .4])[:, None]
                            +u[:, None]*np.array([0., 0., -.003, .003])[:, None])
    extra = variants.reshape(-1, 5)
    return np.vstack((q, extra[contact.screen(geometry, extra)]))


def objective(paths, peaks, origin, goal, q, risk):
    """Optimize distance, cross-track error and *joint* chance of finishing."""
    miss, endpoint = v38.metrics(paths, origin, goal)
    bound = np.maximum(peaks.max(2), endpoint)
    worst = bound.max(1)
    axis = goal-origin[0, :2]
    normal = np.array([-axis[1], axis[0]])/max(np.linalg.norm(axis), 1.e-8)
    cross = abs((paths[:, :, -1, 0, :2]-goal)@normal)
    prob = np.ones(1) if miss.shape[1] == 1 else beam.PROB
    hit = np.clip((.012-miss)/.005, 0., 1.)*np.clip((.022-bound)/.005, 0., 1.)
    cost = (.32*miss+.68*np.maximum(miss-.006, 0.)+.16*cross
            +.085*bound+1.05*np.maximum(bound-.016, 0.)-.016*hit)
    # A first contact near the limit leaves little room to recover on the next push.
    first = np.maximum(peaks[:, :, 0], np.linalg.norm(
        paths[:, :, 0, 1:, :2]-origin[1:, :2], axis=-1).max(2)).max(1)
    reserve = (1.55*np.maximum(first-.014, 0.)+.0015) if paths.shape[2] > 1 else 0.
    score = cost@prob+.16*cost.max(1)+reserve+.0025*risk-.002*q
    return score, worst, ((miss <= .01) & (bound <= LIMIT))@prob


def search(state, goal, remaining, cache, layout, mode, history, points, *, policy=None):
    origin = history[0][0]
    geometry = contact.frame(state, layout)
    distance = np.linalg.norm(state[0, :2]-goal)
    multi = remaining >= 2 and distance > (.040 if policy is None else policy.threshold)
    stage = 'align' if multi else 'finish'
    model = cache['uniform' if mode == 'uniform' or policy is not None else 'hard']
    stats, reviewed, levels = {}, [], []
    extra_count = 0

    def solve(u, material):
        raw, counts, peaks = cache['engine'].predict(state, u, layout, material,
                                                      reset_xy=origin[:, :2])
        reach._sum(stats, counts)
        path = residual.correct(cache['residual'], state, origin, goal, u, raw)
        path = correct.apply(model, state, origin, goal, u, path, layout)
        q, risk = critic.infer(cache['event'], state, origin, goal, remaining, u, path, history)
        rank, peak, hits = objective(path, peaks, origin, goal, q, risk)
        if policy is not None:
            rank = policy.rank(path, rank, peak, origin, goal, layout, remaining)
        return path, peaks, q, risk, rank, peak, hits

    def review(u, bodies, nominal, n):
        h = u.shape[1]
        rank, peak = nominal[4:6]
        ok = np.flatnonzero(peak <= LIMIT)
        shortlist = ok[reach._diverse(u[ok], rank[ok], n, .048)]
        levels.append(dict(h=h, proposed=len(u), safe=len(ok), verified=len(shortlist)))
        if not len(shortlist):
            return
        p, raw, q, risk, cost, bound, hit = solve(u[shortlist], points)
        for j, i in enumerate(shortlist):
            shift = p[j, :, 0, 0, :2]-p[j, 0, 0, 0, :2]
            reviewed.append(dict(commands=u[i].tolist(), body=int(bodies[i]), path=p[j, 0].tolist(),
                peak_mm=float(bound[j]*1000), raw_peaks_mm=(raw[j]*1000).tolist(),
                predicted_hit_mass=float(hit[j]), q=float(q[j]), risk=float(risk[j]),
                cost_m=float(cost[j]), feasible=bool(bound[j] <= LIMIT),
                sigma_mm=float(1000*np.sqrt((shift**2).sum(1)@beam.PROB))))

    queues, bodies = initial(state, goal, layout, 2 if multi else 1, cache['follow'], not cache['moves'])
    if multi:
        # Retain a few longer target-first alternatives when the short staging
        # moves leave too little travel for the second contact.
        rays = contact.proposals(state, goal, geometry, 2)[3::4]
        queues = np.concatenate((queues, rays[:, None]))
        bodies = np.r_[bodies, np.zeros(len(rays), int)]
    if not len(queues):
        return dict(commands=[], reason='no admissible contact')
    pred = solve(queues, points[:1])
    if not multi and mode != 'coarse':
        ids = reach._diverse(queues, pred[4]+2.*np.maximum(pred[5]-.019, 0.), 9, .11)
        extra = counterfactual(queues[ids, 0], pred[0][ids, 0, 0], state, goal, geometry)
        if len(extra):
            extra_count = len(extra)
            queues = np.concatenate((queues, extra[:, None]))
            bodies = np.zeros(len(queues), int)
            pred = tuple(np.concatenate((a, b)) for a, b in zip(pred, solve(extra[:, None], points[:1])))
    review(queues, bodies, pred, 3 if multi else 6)
    if multi and policy is None:
        for item in reviewed:
            # The last contact has a dedicated controller. Avoid spending its
            # displacement allowance on an incomplete single push.
            unresolved = np.linalg.norm(np.array(item['path'][0][0][:2])-goal) > .010
            if unresolved:
                item['cost_m'] += .0015*max(item['peak_mm']-13., 0.)
    if multi:
        poses = pred[0][:, 0, 0]
        branch, parents = [], []
        ids = v38.parents(queues[:, 0], bodies, poses, state, goal, origin, layout)
        if policy is not None:
            ids = policy.parents(ids, queues, pred[4], pred[5], bodies)
        for i in ids:
            if pred[5][i] > LIMIT:
                continue
            g = contact.frame(poses[i], layout)
            options = actions.finish(poses[i], goal, g, compact=True)
            branch.extend(options)
            parents.extend([i]*len(options))
        if parents:
            joint = np.stack((queues[parents, 0], np.array(branch)), 1)
            review(joint, bodies[parents], solve(joint, points[:1]), 5)

    allowed = [i for i, item in enumerate(reviewed) if item['feasible']]
    trace = dict(stage=stage, counterfactuals=extra_count, solver=stats, h=len(levels),
                 cap=2 if multi else 1, levels=levels, finalists=reviewed)
    calls = stats['ticks']//60
    if not allowed:
        trace.update(selected=None, body=None, route='stop', q=None, risk=None, peak_mm=None)
        return dict(commands=[], reason='no verified trajectory within drift limit',
                    horizon=trace, evaluated=calls)
    best = min(allowed, key=lambda i: reviewed[i]['cost_m'])
    item = reviewed[best]
    bend = reach._routes(np.array(item['path'][:1]), state, goal)[0]
    route = 'move' if item['body'] else ('detour' if len(item['commands']) > 1 and bend > .010 else 'direct')
    trace.update(selected=best, route=route, **{k: item[k] for k in ('body', 'q', 'risk', 'peak_mm')})
    return dict(commands=item['commands'], predicted=item['path'], evaluated=calls, horizon=trace,
                cost_m=item['cost_m'], sigma_mm=item['sigma_mm'])


def plan(observed, goal, remaining, models, inferred, mode, history, *, policy=None):
    if remaining < 1 or len(history)+remaining != BUDGET or mode not in ('v38','uniform','blind','coarse','full'):
        raise ValueError('Invalid V42 decision')
    if mode == 'v38' or not history:
        return v38.plan(observed, goal, remaining, models, inferred, 'sequence', history)
    cache = models[2]
    if np.linalg.norm(observed[0, :2]-goal) <= .0097:
        return dict(commands=[], reason='within goal tolerance')
    if np.linalg.norm(observed[1:, :2]-history[0][0][1:, :2], axis=1).max() > LIMIT:
        return dict(commands=[], reason='observed neighbor beyond drift limit')
    valid = [history[i] for i in cache['target_steps']]
    z, post = beam.update(valid, inferred, models[0][0][0])
    mass, mu = beam.CENTER+z[0, 0, :2]*beam.WIDTH
    choice = search(observed, goal, remaining, cache, inferred, mode, history, beam._points(z, post),
                    policy=policy)
    if choice['commands']:
        if choice['horizon']['body']:
            cache['moves'] += 1
        else:
            cache['target_steps'].append(len(history))
        cache['follow'] = np.array(choice['commands'][1]) if len(choice['commands']) > 1 else None
    return dict(**choice, estimated_mass=float(mass), estimated_friction=float(mu), hypotheses=post.tolist())
