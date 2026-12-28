"""Receding-horizon search with a failure-trained policy and physical prefix reuse."""
import numpy as np

from coupled_lab import planner as beam
from horizon_lab import critic
from horizon_lab.planner import LIMIT, warmup
from reach_lab import contact, residual
from reach_lab import planner as reach
from refine_lab import correct, planner as local
from sequence_lab import actions, planner as v38
from steer_lab import viability
from . import branch, policy, servo
from .robot import MODEL, VIABILITY, HARD, BUDGET

REVIEW = (2, 3, 2, 1)


def load_models(path=MODEL):
    models = local.load_models(HARD)
    models[2].update(improve=policy.load(path), reach=viability.load(VIABILITY))
    return models


def horizon(distance, remaining):
    return min(remaining, 1 if distance <= .019 else 2 if distance < .045 else
               3 if distance < .073 else 4)


def bypass(state, goal, geometry):
    """Aim for a lateral waypoint before the narrow part of the approach."""
    p = state[0, :2]
    u = goal-p
    v = np.array([-u[1], u[0]])/max(np.linalg.norm(u), 1.e-9)
    v *= np.sign(v@contact.away_from_neighbor(state, goal))
    # Vary the contact lever arm independently of the requested detour.
    offset = np.tile([-.018, -.007, .007, .018], 4)
    way = (np.repeat([.48, .65, .75, .88], 4)[:, None]*u
           +np.repeat([.018, .028, .037, .025], 4)[:, None]*v)
    rays, ok = contact.rays(geometry, p, np.arctan2(way[:, 1], way[:, 0]), offset,
                            np.linalg.norm(way, axis=1)+.002)
    return rays[ok]


def initial(state, goal, geometry, cache, depth, direct):
    cmd = actions.finish(state, goal, geometry, compact=depth > 1)
    carry = cache['follow']
    if carry is not None and contact.screen(geometry, carry[None])[0]:
        cmd = np.vstack((carry, cmd))
    if depth > 1 and not direct:
        stage = contact.proposals(state, goal, geometry, 2)
        cmd = np.vstack((cmd, bypass(state, goal, geometry), stage[::3], stage[7::12]))
    labels = np.zeros(len(cmd), dtype=int)
    if depth > 1 and not direct and not cache['moves']:
        moves, j = actions.obstacle(state, geometry, goal)
        labels = np.r_[labels, np.full(len(moves), j, dtype=int)]
        cmd = np.vstack((cmd, moves))
    return cmd, labels


def extend(layer, paths, safe, rank, state, goal, origin, layout, depth, mode, *, parent_limit=None):
    end = paths[:, 0, -1]
    dist = np.linalg.norm(end[:, 0, :2]-goal, axis=1)
    bend = reach._routes(end, state, goal)
    drift = np.linalg.norm(end[:, 1:, :2]-origin[1:, :2], axis=-1).max(1)
    gap = reach._goal_depth(end, goal+.007*contact.away_from_neighbor(state, goal), layout)
    approach = (1.18*gap+.85*np.maximum(drift-.010, 0.)+.18*abs(bend-.020)
                +.28*abs(dist-.5*np.linalg.norm(goal-state[0, :2]))+.14*rank)
    count = {2: 6, 3: 3, 4: 2}[depth] if parent_limit is None else parent_limit
    ix = np.flatnonzero(safe & (dist > .006))
    if not len(ix):
        return None
    parents = []
    if depth == 2 and mode != 'direct':
        for mask, cost in ((layer.bodies > 0, gap+.45*abs(drift-.012)),
                           ((bend > .011) & (layer.bodies == 0), approach)):
            options = ix[mask[ix]]
            if len(options):
                parents.append(int(options[cost[options].argmin()]))
    merit = approach if depth == 2 else rank+.4*gap
    parents.extend(ix[reach._diverse(layer.commands[ix], merit[ix], count, .15)])
    more, source = [], []
    for i in list(dict.fromkeys(parents))[:count]:
        g = contact.frame(end[i], layout)
        candidates = actions.finish(end[i], goal, g, compact=True)
        if len(candidates):
            slots = min(len(candidates), {2: 6, 3: 5, 4: 4}[depth])
            chosen = np.linspace(0, len(candidates)-1, slots).round().astype(int)
            more.extend(candidates[chosen])
            source.extend([i]*slots)
        if depth == 2 and dist[i] > .050 and mode != 'direct':
            extra = bypass(end[i], goal, g)
            if len(extra):
                more.extend(extra[::max(1, len(extra)//2)][:2])
                source.extend([i]*min(2, len(extra)))
    return (np.asarray(more), source) if source else None


def assess(paths, peaks, origin, goal, advantage, recovery):
    """Measure target progress and whole-path risk in each material lane."""
    miss, endpoint = v38.metrics(paths, origin, goal)
    d = paths.shape[2]
    prob = np.ones(1) if miss.shape[1] == 1 else beam.PROB
    joint = np.maximum(endpoint, peaks.max(2))
    bound = joint.max(1)
    first = np.maximum(peaks[:, :, 0], np.linalg.norm(
        paths[:, :, 0, 1:, :2]-origin[1:, :2], axis=-1).max(2))
    axis = goal-origin[0, :2]
    axis /= max(np.linalg.norm(axis), 1.e-9)
    deficit = (goal-paths[:, :, -1, 0, :2])@axis
    lateral = abs((goal-paths[:, :, -1, 0, :2])@np.array([-axis[1], axis[0]]))
    hit = np.clip((.012-miss)/.005, 0., 1.)*np.clip((.022-joint)/.005, 0., 1.)
    loss = (.24*miss+.76*np.maximum(miss-.007, 0.)+.18*np.maximum(deficit-.008, 0.)
            +.08*lateral+.08*joint+.95*np.maximum(joint-.016, 0.)-.019*hit)
    reserve = np.maximum(first.max(1)-.014, 0.)*(1.4 if d > 1 else .28)
    rank = (loss@prob+.14*loss.max(1)+reserve+.0013*(d-1)
            +advantage-.012*np.minimum(recovery, .90))
    return rank, bound, ((miss <= .010) & (joint <= LIMIT))@prob


def search(state, origin, goal, layout, cache, remaining, mode, points, history, *, strategy=None):
    geometry = contact.frame(state, layout)
    cap = horizon(np.linalg.norm(state[0, :2]-goal), remaining)
    joint = getattr(strategy, 'joint', False)
    if joint:
        if remaining != 2:
            raise ValueError('Joint terminal review requires two strokes')
        cap = 2
    cmd, bodies = (initial(state, goal, geometry, cache, cap, mode == 'direct')
                   if strategy is None else strategy.initial(geometry, cache, cap))
    if not len(cmd):
        return dict(commands=[], reason='no admissible contact')
    stats, reviewed, levels = {}, [], []
    tree = branch.Branch(cache['engine'], state, origin, layout, points[0], stats)
    layer = tree.extend(cmd, bodies)
    extras = 0

    def forecast(u, raw):
        p = residual.correct(cache['residual'], state, origin, goal, u, raw, extended=True)
        return correct.apply(cache['uniform'], state, origin, goal, u, p, layout)

    def advice(u, paths):
        after = paths[:, 0, 0]
        value = viability.predict(cache['reach'], after, origin, goal, layout, remaining-1)
        if strategy is not None:
            return strategy.advice(u[:, 0], after, value, cache)
        penalty = (policy.cost(cache['improve'], state, origin, goal, u[:, 0], after, layout, remaining)
                   if mode != 'novalue' else np.zeros(len(u)))
        # A free approach on the open side protects a future push. A direct
        # line close to the neighbor can use up the drift allowance early.
        bonus = np.zeros(len(u))
        if remaining >= 3 and mode != 'direct':
            turn = reach._routes(after, state, goal)
            moved = np.linalg.norm(after[:, 1:, :2]-origin[1:, :2], axis=-1).max(1)
            free = np.clip((.012-moved)/.008, 0., 1.)
            bonus = .006*free*np.clip((turn-.005)/.012, 0., 1.)
        return penalty-bonus, value, penalty

    objective = assess if strategy is None else strategy.assess
    for depth in range(1, cap+1):
        u = layer.commands
        p = forecast(u, layer.raw)
        if depth == 1:
            adjust, recover, policy_cost = advice(u, p)
        else:
            adjust, recover, policy_cost = adjust[parents], recover[parents], policy_cost[parents]
        rank, peak, _ = objective(p, layer.peaks, origin, goal, adjust, recover)
        if cap == 1 and not getattr(strategy, 'short_only', False):
            ids = reach._diverse(u, rank+2.*np.maximum(peak-.018, 0.), 6 if strategy is None else 3, .12)
            more = local.counterfactual(u[ids, 0], p[ids, 0, 0], state, goal, geometry)
            if len(more):
                extras = len(more)
                ext = tree.extend(more, np.zeros(extras, int))
                ep = forecast(ext.commands, ext.raw)
                a, r, pc = advice(ext.commands, ep)
                policy_cost = np.r_[policy_cost, pc]
                adjust, recover = np.r_[adjust, a], np.r_[recover, r]
                layer = branch.Layer(*(np.concatenate((getattr(layer, k), getattr(ext, k)))
                                       for k in branch.Layer.__dataclass_fields__))
                p, u = np.concatenate((p, ep)), layer.commands
                rank, peak, _ = objective(p, layer.peaks, origin, goal, adjust, recover)
        safe = peak <= LIMIT
        pool = np.flatnonzero(safe)
        levels.append(dict(h=depth, proposed=len(u), safe=len(pool), verified=0))
        if len(pool):
            count = 6 if cap == 1 else REVIEW[depth-1]
            if strategy is not None:
                count = strategy.reviews(cap, depth)
            shortlist = pool[reach._diverse(u[pool], rank[pool], count, .07)]
            levels[-1]['verified'] = len(shortlist)
            raw, counts, peaks = cache['engine'].predict(state, u[shortlist], layout, points,
                                                         reset_xy=origin[:, :2])
            reach._sum(stats, counts)
            final = forecast(u[shortlist], raw)
            _, risk = critic.infer(cache['event'], state, origin, goal, remaining,
                                   u[shortlist], final, history)
            cost, bound, hit = objective(final, peaks, origin, goal, adjust[shortlist], recover[shortlist])
            for j, i in enumerate(shortlist):
                shift = final[j, :, 0, 0, :2]-final[j, 0, 0, 0, :2]
                reviewed.append(dict(commands=u[i].tolist(), body=int(layer.bodies[i]),
                    path=final[j, 0].tolist(), peak_mm=float(bound[j]*1000),
                    raw_peaks_mm=(peaks[j]*1000).tolist(), predicted_hit_mass=float(hit[j]),
                    q=float(recover[i]), risk=float(risk[j]), policy_cost_mm=float(1000*policy_cost[i]),
                    detour_bonus_mm=float(1000*(policy_cost[i]-adjust[i])),
                    cost_m=float(cost[j]), feasible=bool(bound[j] <= LIMIT),
                    sigma_mm=float(1000*np.sqrt((shift**2).sum(1)@beam.PROB))))
                if strategy is not None:
                    strategy.log(reviewed[-1], adjust[i], policy_cost[i])
            if not joint and ((hit >= .83) & (bound <= .018)).any():
                break
        if depth == cap:
            break
        children = (extend(layer, p, safe, rank, state, goal, origin, layout, depth+1, mode)
                    if strategy is None else strategy.children(layer, p, safe, rank, depth+1))
        if children is None:
            break
        commands, parents = children
        layer = tree.extend(commands, parents, layer)

    trace = dict(stage='finish' if cap == 1 else 'align', counterfactuals=extras, solver=stats,
                 h=len(levels), cap=cap, levels=levels, finalists=reviewed)
    if strategy is not None:
        trace.update(strategy.settings())
    common = dict(horizon=trace, evaluated=stats['ticks']//60)
    valid = [i for i, r in enumerate(reviewed) if r['feasible']]
    if not valid:
        trace.update(selected=None, body=None, route='stop', q=None, risk=None, peak_mm=None)
        return dict(commands=[], reason='no verified trajectory within drift limit', **common)
    best = min(valid, key=lambda i: reviewed[i]['cost_m'])
    item = reviewed[best]
    bend = reach._routes(np.array(item['path'][:1]), state, goal)[0]
    route = 'move' if item['body'] else ('detour' if len(item['commands']) > 1 and bend > .010 else 'direct')
    trace.update(selected=best, route=route, **{k: item[k] for k in ('body','q','risk','peak_mm')})
    return dict(commands=item['commands'], predicted=item['path'], cost_m=item['cost_m'],
                sigma_mm=item['sigma_mm'], **common)


def decide(observed, goal, remaining, models, inferred, mode, history, *, factory=None):
    if ((factory is None and mode not in ('v38','full','novalue','fixed','direct'))
            or remaining < 1 or len(history)+remaining != BUDGET):
        raise ValueError('Invalid V46 decision')
    if mode == 'v38' or not history:
        return v38.plan(observed, goal, remaining, models, inferred, 'sequence', history)
    cache, origin = models[2], history[0][0]
    if np.linalg.norm(observed[0, :2]-goal) <= .0098:
        return dict(commands=[], reason='within goal tolerance')
    if np.linalg.norm(observed[1:, :2]-origin[1:, :2], axis=1).max() > LIMIT:
        return dict(commands=[], reason='observed neighbor beyond drift limit')
    valid = [history[i] for i in cache['target_steps']]
    z, post = beam.update(valid, inferred, models[0][0][0])
    mass, mu = beam.CENTER+z[0, 0, :2]*beam.WIDTH
    strategy = factory(observed, origin, goal, inferred, remaining, mode, mu) if factory else None
    result = search(observed, origin, goal, inferred, cache, remaining, mode, beam._points(z, post), history,
                    strategy=strategy)
    if result['commands']:
        if result['horizon']['body']:
            cache['moves'] += 1
        else:
            cache['target_steps'].append(len(history))
        cache['follow'] = np.array(result['commands'][1]) if len(result['commands']) > 1 else None
    return dict(**result, estimated_mass=float(mass), estimated_friction=float(mu), hypotheses=post.tolist())


def plan(observed, goal, remaining, models, inferred, mode, history):
    plan = decide(observed, goal, remaining, models, inferred, mode, history)
    vision = servo.select(mode, len(history), plan)
    plan['requested_hz'] = 0. if vision is None else 7.5 if vision is servo.Sparse else 15.
    return plan
