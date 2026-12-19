"""V38 bounded contact sequence search. Execute only the first stroke after each observation."""
import numpy as np

from coupled_lab import planner as beam
from reach_lab import contact, residual
from reach_lab import planner as previous
from reach_lab.planner import load_models, warmup
from .actions import finish, obstacle, refine


def metrics(paths, origin, goal):
    miss = np.linalg.norm(paths[:, :, -1, 0, :2]-goal, axis=-1)
    drift = np.linalg.norm(paths[:, :, :, 1:, :2]-origin[1:, :2], axis=-1).max((2, 3))
    return miss, drift


def cost(paths, origin, goal):
    """Smooth joint margins and a worst-case excess, in equivalent metres."""
    miss, drift = metrics(paths, origin, goal)
    penalty = (.18*miss+.82*np.maximum(miss-.007, 0.)
               +.10*drift+1.18*np.maximum(drift-.016, 0.))
    # Reward a simultaneous hit in the same hypothesis. Avoid averaging
    # separate marginal successes from mutually exclusive worlds.
    joint = np.clip((.013-miss)/.006, 0., 1.)*np.clip((.023-drift)/.006, 0., 1.)
    score = penalty-.016*joint
    mean = score[:, 0] if score.shape[1] == 1 else score@beam.PROB
    # An early violation is irreversible, even if a later stroke moves the
    # neighbor back. Leave headroom for the next closed-loop correction.
    first = np.linalg.norm(paths[:, :, 0, 1:, :2]-origin[1:, :2], axis=-1).max((1, 2))
    reserve = 1.65*np.maximum(first-.014, 0.) if paths.shape[2] > 1 else 0.
    return mean+.18*penalty.max(1)+reserve


def parents(commands, body, poses, state, goal, origin, layout):
    """Reserve beam capacity for a bypass and for low-drift obstacle moves."""
    dist = np.linalg.norm(poses[:, 0, :2]-goal, axis=1)
    drift = np.linalg.norm(poses[:, 1:, :2]-origin[1:, :2], axis=2).max(1)
    bend = previous._routes(poses, state, goal)
    aim = goal+.007*contact.away_from_neighbor(state, goal)
    gap = previous._goal_depth(poses, aim, layout)
    target = np.flatnonzero(body == 0)
    rank = (1.35*gap+1.6*np.maximum(drift-.009, 0.)+.24*abs(bend-.016)
            +.42*abs(dist-.50*np.linalg.norm(state[0, :2]-goal)))
    moves = np.flatnonzero((body != 0) & (drift <= .0195))
    pick = []
    if len(moves):
        # Give the near piece room to turn in either direction.
        rank_move = gap+.35*abs(drift-.013)
        pick.extend(moves[previous._diverse(commands[moves, None], rank_move[moves], 2, .09)])
    bypass = np.flatnonzero((bend > .010) & (body == 0))
    if len(bypass):
        pick.append(bypass[rank[bypass].argmin()])
    pick.extend(target[previous._diverse(commands[target, None], rank[target], 8, .24)])
    return list(dict.fromkeys(pick))[:7]


def search(state, goal, remaining, cache, layout, mode, origin, points):
    geometry = contact.frame(state, layout)
    multi = remaining >= 2 and mode != 'greedy'
    stats = {}

    def rollout(queues, material):
        raw, counts = cache['engine'].predict(state, queues, layout, material)
        previous._sum(stats, counts)
        return residual.correct(cache['residual'], state, origin, goal, queues, raw)

    carry = cache.get('follow')
    direct = finish(state, goal, geometry, compact=multi)
    if carry is not None and contact.screen(geometry, carry[None])[0]:
        direct = np.vstack((carry, direct))
    commands = direct
    body = np.zeros(len(commands), int)
    if multi:
        stage = contact.proposals(state, goal, geometry, 2)
        commands = np.vstack((direct, stage))
        body = np.zeros(len(commands), int)
        if mode == 'sequence' and cache['moves'] == 0:
            moves, j = obstacle(state, geometry, goal)
            body = np.r_[body, np.full(len(moves), j, int)]
            commands = np.vstack((commands, moves))
    if not len(commands):
        return None
    first = rollout(commands[:, None], points[:1])
    middle = first[:, 0, 0]
    nominal = first
    queues = commands[:, None]
    labels = body
    expanded = 0
    if multi:
        branch, ids = [], []
        for i in parents(commands, body, middle, state, goal, origin, layout):
            # The second stroke is relative to a predicted pose. It receives
            # no future camera data and is re-screened before any execution.
            g = contact.frame(middle[i], layout)
            options = finish(middle[i], goal, g, compact=True)
            branch.extend(options)
            ids.extend([i]*len(options))
        if ids:
            expanded = len(ids)
            queues = np.stack((commands[ids], np.array(branch)), 1)
            labels = body[ids]
            nominal = rollout(queues, points[:1])
    else:
        leaders = previous._diverse(queues, cost(first, origin, goal), 14, .11)
        extra = refine(commands[leaders], middle[leaders], goal, geometry,
                       contact.away_from_neighbor(state, goal))
        if len(extra):
            queues = np.concatenate((queues, extra[:, None]))
            nominal = np.concatenate((first, rollout(extra[:, None], points[:1])))
            labels = np.zeros(len(queues), int)

    shortlist = previous._diverse(queues, cost(nominal, origin, goal), 6, .05)
    finals = queues[shortlist]
    ids = labels[shortlist]
    paths = rollout(finals, points)
    objective = cost(paths, origin, goal)
    if not np.isfinite(objective).all():
        raise RuntimeError('Invalid contact score')
    best = int(objective.argmin())
    selected = finals[best]
    predicted = paths[best, 0]
    bend = previous._routes(predicted[:1], state, goal)[0]
    route = 'move' if ids[best] else ('detour' if len(selected) == 2 and bend > .010 else 'direct')
    shift = paths[best, :, 0, 0, :2]-predicted[0, 0, :2]
    miss, drift = metrics(nominal, origin, goal)
    log = dict(body=int(ids[best]), route=route, first_choices=len(commands),
               move_options=int(np.count_nonzero(body)), expanded=expanded, screened=len(queues),
               nominal_hits=int(((miss <= .010) & (drift <= .020)).sum()),
               queues=finals.tolist(), bodies=ids.tolist(), paths=paths.tolist(),
               objective_m=objective.tolist(), selected=best, solver=stats)
    return dict(commands=selected.tolist(), predicted=predicted.tolist(), cost_m=float(objective[best]),
                evaluated=stats['ticks']//60, sigma_mm=float(1000*np.sqrt((shift**2).sum(1)@beam.PROB)),
                sequence=log)


def plan(observed, goal, remaining, models, inferred, mode, history):
    if (mode not in ('v36', 'greedy', 'target', 'sequence') or remaining < 1
            or remaining+len(history) not in (3, 5) or not np.isfinite(observed).all()):
        raise ValueError('Unexpected V38 decision')
    if mode == 'v36':
        return previous.plan(observed, goal, remaining, models, inferred, 'full', history)
    cache = models[2]
    if not history:
        cache.update(follow=None, moves=0, target_steps=[0])
        return previous.plan(observed, goal, 3, models, inferred, 'full', [])
    # The target-property inverse model has no support for probing a neighbor.
    valid = [history[i] for i in cache['target_steps']]
    z, post = beam.update(valid, inferred, models[0][0][0])
    mass, mu = beam.CENTER+z[0, 0, :2]*beam.WIDTH
    props = dict(estimated_mass=float(mass), estimated_friction=float(mu), hypotheses=post.tolist())
    if np.linalg.norm(observed[0, :2]-goal) <= .0095:
        return dict(commands=[], reason='within goal tolerance', **props)
    choice = search(observed, goal, remaining, cache, inferred, mode, history[0][0], beam._points(z, post))
    if choice is None:
        return dict(commands=[], reason='no admissible stroke', **props)
    cache['follow'] = np.array(choice['commands'][1]) if len(choice['commands']) == 2 else None
    if choice['sequence']['body']:
        cache['moves'] += 1
    else:
        cache['target_steps'].append(len(history))
    return dict(**choice, **props)
