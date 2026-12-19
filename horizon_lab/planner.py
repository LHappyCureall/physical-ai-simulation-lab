"""Variable-length, peak-constrained contact search with learned event scores."""
import numpy as np

from coupled_lab import planner as beam
from reach_lab import contact, residual
from reach_lab import planner as reach
from sequence_lab import actions, planner as v38
from . import critic
from .robot import PRIOR, BUDGET

LIMIT = .020
REVIEW = (4, 3, 2, 1)
BRANCH = (0, 5, 3, 2)


def load_models(path):
    models = v38.load_models(PRIOR)
    models[2]['event'] = critic.load(path)
    return models


def warmup(models, layout, gpu=False):
    return v38.warmup(models, layout, gpu=gpu)


def ceiling(remaining, state, goal, mode):
    """Independent of the wall clock, so every branch can be regenerated."""
    if mode == 'short':
        return 1
    d = np.linalg.norm(state[0, :2]-goal)
    return min(remaining, 1 if d < .024 else 2 if d < .048 else 3 if d < .080 else 4)


def initial(state, goal, layout, depth, carry, may_move):
    geometry = contact.frame(state, layout)
    cmds = actions.finish(state, goal, geometry, compact=depth > 1)
    if carry is not None and contact.screen(geometry, carry[None])[0]:
        cmds = np.vstack((carry, cmds))
    if depth > 1:
        # Leave room in the budget for longer continuations.
        stage = contact.proposals(state, goal, geometry, 2)
        cmds = np.vstack((cmds, stage[np.arange(len(stage)) % 4 != 3]))
    labels = np.zeros(len(cmds), dtype=int)
    if depth > 1 and may_move:
        nudges, body = actions.obstacle(state, geometry, goal)
        cmds = np.vstack((cmds, nudges))
        labels = np.r_[labels, np.full(len(nudges), body, dtype=int)]
    return cmds[:, None], labels


def placement(end, origin, goal, layout):
    """Search for a target translation and compatible *joint* yaw configuration.

    SAT uses both predicted neighbor orientations and target attitude. The two
    short offset alternatives stay inside the position tolerance. Turns are
    evaluated from rigid trajectories, never imposed on simulator bodies.
    """
    away = contact.away_from_neighbor(origin, goal)
    lateral = np.array([-away[1], away[0]])
    offsets = .006*away+np.array([-.0045, .0045])[:, None]*lateral
    gap = np.minimum.reduce([reach._goal_depth(end, goal+a, layout) for a in offsets])
    change = np.abs(residual.wrap(residual.yaw(end)-residual.yaw(origin)))
    shift = np.linalg.norm(end[:, 1:, :2]-origin[1:, :2], axis=-1)
    # Rotation can create space, but avoid unnecessary spin of the protected bodies.
    return gap+.001*change[:, 0]+.002*change[:, 1:].sum(1)+.08*shift.sum(1)


def assess(paths, peaks, origin, goal, q, risk, depth):
    """Use each material point's trajectory peak, including corrected endpoints."""
    miss, endpoint = v38.metrics(paths, origin, goal)
    maximum = np.maximum(endpoint, peaks.max(2))
    bound = maximum.max(1)
    mean = lambda v: v[:, 0] if v.shape[1] == 1 else v@beam.PROB
    hit = (miss <= .0095) & (maximum <= .019)
    value = mean(.22*miss+.78*np.maximum(miss-.006, 0.)+.075*maximum
                 +.55*np.maximum(maximum-.016, 0.)-.010*hit)
    first = np.maximum(peaks[:, :, 0], np.linalg.norm(
        paths[:, :, 0, 1:, :2]-origin[1:, :2], axis=-1).max(2)).max(1)
    value += (.15*miss.max(1)+.65*np.maximum(first-.015, 0.)+.0012*(depth-1)
              -.006*q+.007*risk)
    return value, bound, mean(hit.astype(float))


def reserve_cost(paths, peaks, state, origin, goal, layout, remaining):
    """Spend disturbance late and avoid using the last stroke on an idle tap.

    A neighbor-first action can unlock a later placement. Use the predicted
    remaining target miss at each stage to relax the reserve as the goal nears.
    This soft preference never changes the hard 20 mm feasibility gate.
    """
    miss = np.linalg.norm(paths[..., 0, :2]-goal, axis=-1)
    drift = np.maximum(peaks, np.linalg.norm(paths[..., 1:, :2]-origin[1:, :2], axis=-1).max(-1))
    allowance = .017-.010*np.clip((miss-.010)/.040, 0., 1.)
    excess = np.maximum(drift-allowance, 0.).max((1, 2))
    # Discourage sliding into a narrow dead end. A high-rotation, low-drift
    # intermediate pose can still have a favorable separating-axis gap.
    end = paths[:, 0, -1]
    gap = placement(end, origin, goal, layout)
    unresolved = np.clip((miss[:, 0, -1]-.010)/.016, 0., 1.)
    gain = np.linalg.norm(state[0, :2]-goal)-miss[:, 0, -1]
    stall = np.clip(.006-gain, 0., .012)
    early = remaining > paths.shape[2]
    return (.95*excess+.38*gap*unresolved if early else .25*excess)+1.4*stall*unresolved


def expand(queues, labels, end, peak, score, state, origin, goal, layout, depth, *, reserve=False):
    """Keep distinct approaches, with a slot for a detour and an eccentric tap."""
    size = BRANCH[depth-1]
    distance = np.linalg.norm(end[:, 0, :2]-goal, axis=-1)
    remaining = np.linalg.norm(state[0, :2]-goal)
    bend = reach._routes(end, state, goal)
    # Keep prefixes with a reachable next approach. Favor low goal overlap and
    # modest progress, without discarding a nearly complete push.
    rank = (1.15*placement(end, origin, goal, layout)
            +.29*abs(distance-remaining*.52**(depth-1))+.15*abs(bend-.012)
            +.92*np.maximum(peak-.011, 0.)+.16*score)
    if reserve:
        rank += 1.25*np.maximum(peak-.006, 0.)+.18*distance
    ok = np.flatnonzero(peak <= LIMIT)
    if not len(ok):
        return None
    ids = []
    if depth == 2:
        for mask in (labels > 0, (bend > .010) & (labels == 0)):
            pool = ok[mask[ok]]
            if len(pool):
                ids.append(pool[rank[pool].argmin()])
    ids.extend(ok[reach._diverse(queues[ok], rank[ok], size, .15)])
    parents = list(dict.fromkeys(ids))[:size]
    branches, source = [], []
    for i in parents:
        pose = end[i]
        geometry = contact.frame(pose, layout)
        rays = actions.finish(pose, goal, geometry, compact=True)
        if len(rays):
            # Alternate central and eccentric finishes as the beam narrows.
            count = min(len(rays), {2: 5, 3: 4, 4: 3}[depth])
            idx = np.linspace(0, len(rays)-1, count).round().astype(int)
            if reserve and len(rays) >= 6:
                # Keep the central ray and both eccentric directions.
                idx = np.array([0, 1, 2, 3, 4][:count])
            branches.extend(rays[idx])
            source.extend([i]*count)
        if depth < 4 and distance[i] > .040:
            stage = contact.proposals(pose, goal, geometry, 2)
            if len(stage):
                branches.append(stage[len(stage)//2])
                source.append(i)
    if not source:
        return None
    return np.concatenate((queues[source], np.array(branches)[:, None]), 1), labels[source]


def search(state, goal, remaining, cache, layout, mode, history, points):
    origin = history[0][0]
    cap = ceiling(remaining, state, goal, mode)
    reserve = mode == 'reserve'
    if reserve and np.linalg.norm(state[0, :2]-goal) < .045:
        cap = 1
    queues, labels = initial(state, goal, layout, cap, cache['follow'], not cache['moves'])
    if not len(queues):
        return dict(commands=[], reason='no admissible contact')
    stats, reviewed, levels = {}, [], []

    def predict(u, material):
        raw, counts, peaks = cache['engine'].predict(state, u, layout, material,
                                                     reset_xy=origin[:, :2])
        reach._sum(stats, counts)
        path = residual.correct(cache['residual'], state, origin, goal, u, raw, extended=True)
        if mode == 'physics':
            q = risk = np.zeros(len(u))
        else:
            q, risk = critic.infer(cache['event'], state, origin, goal, remaining, u, path, history)
        rank, maximum, chance = assess(path, peaks, origin, goal, q, risk, u.shape[1])
        if reserve:
            rank += reserve_cost(path, peaks, state, origin, goal, layout, remaining)
        return path, peaks, q, risk, rank, maximum, chance

    for depth in range(1, cap+1):
        p, _, _, _, rank, peak, _ = predict(queues, points[:1])
        if cap == 1:
            # Local endpoint corrections are only proposal generators.
            g = contact.frame(state, layout)
            leaders = reach._diverse(queues, rank+3*np.maximum(peak-.018, 0.), 10, .1)
            more = actions.refine(queues[leaders, 0], p[leaders, 0, 0], goal, g,
                                  contact.away_from_neighbor(state, goal))
            if len(more):
                _, _, _, _, other_rank, other_peak, _ = predict(more[:, None], points[:1])
                queues = np.concatenate((queues, more[:, None]))
                labels = np.zeros(len(queues), dtype=int)
                rank, peak = np.r_[rank, other_rank], np.r_[peak, other_peak]
        usable = np.flatnonzero(peak <= LIMIT)
        levels.append(dict(h=depth, proposed=len(queues), safe=len(usable), verified=0))
        if not len(usable):
            break
        ids = usable[reach._diverse(queues[usable], rank[usable], REVIEW[depth-1], .035)]
        levels[-1]['verified'] = len(ids)
        paths, peaks, q, risk, obj, bound, hits = predict(queues[ids], points)
        for j, i in enumerate(ids):
            if not np.isfinite([obj[j], bound[j], q[j], risk[j]]).all():
                raise ValueError('Nonfinite planner score')
            reviewed.append(dict(commands=queues[i].tolist(), body=int(labels[i]),
                path=paths[j, 0].tolist(), peak_mm=float(bound[j]*1000),
                raw_peaks_mm=(peaks[j]*1000).tolist(), predicted_hit_mass=float(hits[j]),
                q=float(q[j]), risk=float(risk[j]), cost_m=float(obj[j]),
                feasible=bool(bound[j] <= LIMIT),
                sigma_mm=float(1000*np.sqrt(np.sum((paths[j, :, 0, 0, :2]
                    -paths[j, 0, 0, 0, :2])**2, axis=1)@beam.PROB))))
        # An already robust terminal solution does not need a longer prefix.
        if depth == cap or ((hits >= .83) & (bound <= .018)).any():
            break
        new = expand(queues, labels, p[:, 0, -1], peak, rank, state, origin, goal, layout,
                     depth+1, reserve=reserve)
        if new is None:
            break
        queues, labels = new

    allowed = [i for i, r in enumerate(reviewed) if r['feasible']]
    log = dict(solver=stats, h=len(levels), cap=cap, levels=levels, finalists=reviewed)
    calls = stats['ticks']//60
    if not allowed:
        log.update(selected=None, body=None, route='stop', q=None, risk=None, peak_mm=None)
        return dict(commands=[], reason='no verified trajectory within drift limit', horizon=log, evaluated=calls)
    best = min(allowed, key=lambda i: reviewed[i]['cost_m'])
    win = reviewed[best]
    bend = reach._routes(np.array(win['path'][:1]), state, goal)[0]
    route = 'move' if win['body'] else ('detour' if len(win['commands']) > 1 and bend > .010 else 'direct')
    log.update(selected=best, route=route, **{k: win[k] for k in ('body', 'q', 'risk', 'peak_mm')})
    return dict(commands=win['commands'], predicted=win['path'], evaluated=calls, horizon=log,
                cost_m=win['cost_m'], sigma_mm=win['sigma_mm'])


def plan(observed, goal, remaining, models, inferred, mode, history):
    if remaining < 1 or len(history)+remaining != BUDGET or mode not in ('v38','short','physics','full','reserve'):
        raise ValueError('Invalid V40 decision')
    if mode == 'v38' or not history:
        return v38.plan(observed, goal, remaining, models, inferred, 'sequence', history)
    cache = models[2]
    origin = history[0][0]
    if np.linalg.norm(observed[0, :2]-goal) <= .0095:
        return dict(commands=[], reason='within goal tolerance')
    if np.linalg.norm(observed[1:, :2]-origin[1:, :2], axis=1).max() > LIMIT:
        return dict(commands=[], reason='observed neighbor beyond drift limit')
    valid = [history[i] for i in cache['target_steps']]
    z, post = beam.update(valid, inferred, models[0][0][0])
    mass, mu = beam.CENTER+z[0, 0, :2]*beam.WIDTH
    choice = search(observed, goal, remaining, cache, inferred, mode, history, beam._points(z, post))
    if choice['commands']:
        if choice['horizon']['body']:
            cache['moves'] += 1
        else:
            cache['target_steps'].append(len(history))
        cache['follow'] = np.array(choice['commands'][1]) if len(choice['commands']) > 1 else None
    return dict(**choice, estimated_mass=float(mass), estimated_friction=float(mu), hypotheses=post.tolist())
