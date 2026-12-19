"""V28 MPC. Use the contact integrator as the transition model for both new policies."""
import numpy as np

from constrained_lab.planner import GRID, update
from implicit_lab import guard, planner as legacy
from object_lab.model import CENTER, WIDTH
from object_lab.planner import allowed
from pose_lab.protocol import commands_for
from spatial_lab.model import load
from .robot import MODES, V23_WEIGHTS


PROB = np.array([1/3, 1/6, 1/6, 1/6, 1/6])
SHIFTS = np.array([0., .010, .018])
# Offset at stroke start and change in y over the stroke, both in metres.
LATERAL = np.array([[0., 0.], [-.013, .018], [.013, -.018], [-.008, -.022], [.008, .022]])


def load_models(path):
    # The Kit launcher calls this only after SimulationApp initialization.
    import torch
    torch.set_num_threads(1)
    return legacy.load_models(V23_WEIGHTS), load(path)


def _points(z, posterior):
    """Five moment-matched target-material points, clipped to the model domain."""
    mu = posterior @ GRID
    dx = GRID-mu
    cov = dx.T @ (dx*posterior[:, None])
    axes = np.linalg.cholesky(3.*cov+1.e-12*np.eye(2)).T
    labels = np.repeat(z.astype(float), len(PROB), axis=0)
    labels[:, 0, :2] = np.clip(mu+np.vstack((np.zeros(2), axes, -axes)), -1., 1.)
    return labels


def _commands(state, goal, horizon, *, continuation=False):
    """Same search space for each objective. Keep short and sideways strokes available."""
    pos = state[0]
    desired = (goal[0]-pos[0])/horizon-.050
    if continuation:
        params = np.array([0., -.016, .016, -.005, -.005])
        offsets, sides = LATERAL[[0, 0, 0, 3, 4]].T
        durations = [.46, .46, .40, .46, .46]
    else:
        params = np.repeat([-.030, -.012, .004, .020], 5)
        offsets, sides = np.tile(LATERAL, (4, 1)).T
        durations = np.repeat([.46, .46, .40, .40], 5)
    end = np.clip(desired+params, -.041, .045)
    # Even a large target miss must leave one short, slow stroke available.
    if continuation:
        end[1] = min(end[1], -.038)
    else:
        end[:5] = np.minimum(end[:5], -.038)
    correction = np.clip((goal[1]-pos[1])/horizon, -.017, .017)
    cmds = commands_for(pos, end, offsets, np.clip(sides+correction, -.030, .030), durations)
    cmds = cmds[allowed(cmds)]
    _, ids = np.unique(cmds, axis=0, return_index=True)
    return cmds[np.sort(ids)]


def _predict(states, commands, layout, points, weights):
    from .paddle import predict
    count, scenarios, n, _ = states.shape
    x = states.reshape(-1, n, 7).copy()
    u = np.repeat(commands, scenarios, axis=0)
    z = np.tile(points, (count, 1, 1))
    end = np.asarray(predict(x, u, layout, z, weights), dtype=float)
    if (end.shape != x.shape or not np.isfinite(end).all()
            or not np.allclose(np.linalg.norm(end[..., 3:], axis=-1), 1., atol=1.e-4)):
        raise ValueError('Invalid V28 paddle forecast')
    return end.reshape(states.shape)


def _placement(origin, goal, end, layout):
    """Choose a desired position for each neighbor jointly with the target stroke."""
    axis = origin[1:, :2]-goal
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1.e-8)
    target = end[:, 0].copy()
    target[:, 0, :2] = goal
    losses = []
    destinations = []
    for shift in SHIFTS:
        scene = origin.copy()
        scene[1:, :2] += shift*axis
        # Target orientation is forecast, neighbor orientation uses the observed reset.
        clearance = guard._clearance(scene, target, layout, endpoint_only=True)
        error = np.linalg.norm(end[:, :, 1:, :2]-scene[None, None, 1:, :2], axis=-1)
        mean = np.einsum('bsn,s->bn', error, PROB)
        losses.append(.36*mean+.10*shift+.52*np.maximum(.002-clearance, 0.))
        destinations.append(scene[1:, :2])
    values = np.stack(losses, axis=-1)
    best = values.argmin(-1)
    desired = np.asarray(destinations)[best, np.arange(len(axis))]
    return values.min(-1).sum(-1), SHIFTS[best], desired


def _costs(paths, origin, goal, layout):
    final = paths[:, :, -1]
    miss = np.linalg.norm(final[:, :, 0, :2]-goal, axis=-1)
    target = miss @ PROB
    drift = np.linalg.norm(paths[:, :, :, 1:, :2]-origin[None, None, None, 1:, :2], axis=-1)
    peak = drift.max(axis=(2, 3))
    tail = legacy._cvar(peak, PROB)
    slack = np.maximum(tail-legacy.LIMIT, 0.)
    penalty, shifts, destinations = _placement(origin, goal, final, layout)
    joint = target+penalty+1.20*slack
    return dict(target_m=target, joint_m=joint, cvar_m=tail, slack_m=slack,
                probability=(peak > legacy.LIMIT) @ PROB, shifts_m=shifts,
                destinations_m=destinations, drift_m=peak)


def _parents(state, goal, first, origin, layout):
    """Keep the leading prefixes of both objectives so the beam is policy-independent."""
    middle = .5*(state[0, :2]+goal)
    scores = _costs(first[:, :, None], origin, middle, layout)
    left = np.argsort(scores['target_m'], kind='stable')
    right = np.argsort(scores['joint_m'], kind='stable')
    # Include a low-disturbance prefix as well as the two objective leaders.
    quiet = np.argmin(scores['target_m']+4.*scores['cvar_m'])
    ranked = [left[0], right[0], quiet, *np.column_stack((left, right)).ravel().tolist()]
    return list(dict.fromkeys(ranked))[:4]


def _search(state, goal, remaining, origin, layout, points, weights, *, predictor=None):
    if predictor is None:
        predictor = _predict
    commands = _commands(state, goal, remaining)
    if not len(commands):
        return None
    initial = np.broadcast_to(state, (len(commands), len(points), *state.shape))
    first = predictor(initial, commands, layout, points, weights)
    total = len(first)
    if remaining == 2:
        ids, follow = [], []
        for j in _parents(state, goal, first, origin, layout):
            # Generate a common continuation at the central forecast and replay
            # that exact command in all scenarios, without observing the future.
            options = _commands(first[j, 0], goal, 1, continuation=True)
            ids.extend([j]*len(options))
            follow.extend(options)
        if ids:
            follow = np.asarray(follow)
            second = predictor(first[ids], follow, layout, points, weights)
            paths = np.stack((first[ids], second), axis=2)
            return np.stack((commands[ids], follow), axis=1), paths, total+len(second)
    return commands[:, None], first[:, :, None], total


def plan(observed, goal, remaining, models, inferred, mode, history):
    if (mode not in MODES or not np.isfinite(observed).all()
            or remaining not in (1, 2, 3) or len(history) != 3-remaining):
        raise ValueError('Invalid V28 observation, policy or history')
    old, weights = models
    if mode in ('risk', 'guard') or not history:
        policy = 'guard' if mode == 'guard' else 'risk'
        return guard.plan(observed, goal, remaining, old, inferred, policy, history)
    z, posterior = update(history, inferred, old[0][0])
    mass, friction = CENTER+z[0, 0, :2]*WIDTH
    props = dict(estimated_mass=float(mass), estimated_friction=float(friction), hypotheses=posterior.tolist())
    if np.linalg.norm(observed[0, :2]-goal) < .007 or observed[0, 0]+.008 > goal[0]:
        return dict(commands=[], reason='within tolerance or below minimum forward stroke', **props)
    points = _points(z, posterior)
    origin = history[0][0]
    proposal = _search(observed, goal, remaining, origin, inferred, points, weights)
    if proposal is None:
        return dict(commands=[], reason='outside workspace', **props)
    queues, paths, count = proposal
    costs = _costs(paths, origin, goal, inferred)
    pick = int(costs[mode+'_m'].argmin())
    delta = paths[pick, :, 0, 0, :2]-paths[pick, 0, 0, 0, :2]
    rms = np.sqrt(np.sum(delta**2, axis=-1) @ PROB)
    log = dict(mode=mode, selected=pick, target_index=int(costs['target_m'].argmin()),
               points=points[:, 0, :2].tolist(), queues=queues.tolist(),
               selected_paths=paths[pick].tolist(), **{k: v.tolist() for k, v in costs.items()})
    return dict(commands=queues[pick].tolist(), predicted=paths[pick, 0].tolist(),
                cost_m=float(costs[mode+'_m'][pick]), evaluated=int(count*len(points)),
                sigma_mm=float(1000*rms), coupled=log, **props)
