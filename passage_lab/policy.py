"""V45 action ranking on an executed-policy archive. NumPy only in the controller."""
from pathlib import Path
import numpy as np

from pose_lab.geometry import CELL
from reach_lab.residual import yaw, wrap

DEFAULT = Path(__file__).resolve().parents[1]/'reference/passage/learning/weights.npz'
BASIC = ('miss', 'drift', 'remaining', 'miss_per_push', 'drift_excess', 'near_goal')
NAMES = BASIC+('undershoot', 'transverse', 'outside', 'neighbor_range', 'outward_motion',
               'reserve', 'support', 'support_after_travel', 'sin_target', 'cos_target',
               'sin_near', 'cos_near', 'yaw_alignment', 'blocked_budget',
               'advance', 'side_travel', 'target_turn', 'near_turn', 'other_motion',
               'command_travel', 'command_forward', 'command_lever', 'approach_side',
               'early_advance', 'early_disturbance', 'off_axis', 'signed_lever', 'stall')
WIDTH = len(NAMES)


def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as z:
        model = dict(z)
    expected = dict(w=(WIDTH, 2), b=(2,), mean=(WIDTH,), std=(WIDTH,), calibration=(2, 2))
    if (model.keys() != expected.keys() or (model['std'] <= 0).any()
            or any(model[k].shape != s or not np.isfinite(model[k]).all() for k, s in expected.items())
            or (model['calibration'][0] < 0.).any()):
        raise ValueError('Invalid V45 action model')
    return model


def _support(cells, angle, direction):
    """Extent of a rotated union of square tiles along world direction."""
    c, s = np.cos(angle), np.sin(angle)
    a, b = direction.T
    x, y = c*a+s*b, c*b-s*a
    return ((x[:, None]*cells[:, 0]+y[:, None]*cells[:, 1]).max(1)
            +.5*CELL*(abs(x)+abs(y)))


def features(state, origin, goal, commands, predicted, layout, remaining):
    s, reset, g, u, p = (np.asarray(x, dtype=float) for x in
                          (state, origin, goal, commands, predicted))
    if (s.shape != (3, 7) or reset.shape != s.shape or g.shape != (2,)
            or u.ndim != 2 or u.shape[1:] != (5,) or p.shape != (len(u), 3, 7)
            or len(layout) != 3 or not all(np.isfinite(x).all() for x in (s,reset,g,u,p))
            or remaining not in (1,2,3,4,5) or np.any(u[:, 4] <= 0)):
        raise ValueError('Invalid V45 candidate batch')
    direction = g-reset[0, :2]
    direction /= max(np.linalg.norm(direction), 1.e-9)
    side = np.array([-direction[1], direction[0]])
    near = 1+int(np.argmin(np.linalg.norm(reset[1:, :2]-g, axis=1)))
    sign = 1. if (reset[near, :2]-g)@side >= 0 else -1.
    error = g-p[:, 0, :2]
    miss = np.linalg.norm(error, axis=1)
    moved = p[:, :, :2]-s[:, :2]
    displacement = p[:, 1:, :2]-reset[1:, :2]
    drift = np.linalg.norm(displacement, axis=2).max(1)
    outward = p[:, near, :2]-g
    distance = np.linalg.norm(outward, axis=1)
    radial = outward/np.maximum(distance[:, None], 1.e-9)
    motion = (displacement[:, near-1]*radial).sum(1)
    reserve = .020-motion
    a = yaw(p)
    turn = abs(wrap(a-yaw(s)))
    gap = (distance+.007-_support(layout[0], a[:, 0], radial)
           -_support(layout[near], a[:, near], -radial))
    phi = np.arctan2(radial[:, 1], radial[:, 0])
    x, y = a[:, 0]-phi, a[:, near]-phi
    delta = u[:, 2:4]-u[:, :2]
    travel = np.linalg.norm(delta, axis=1)
    ray = delta/np.maximum(travel[:, None], 1.e-9)
    lever = ((s[0, 0]-u[:, 0])*ray[:, 1]-(s[0, 1]-u[:, 1])*ray[:, 0])
    advance = moved[:, 0]@direction
    early = remaining >= 3
    return np.column_stack((
        miss, drift, np.full(len(u), remaining), miss/max(remaining-1,1),
        np.maximum(0., drift-.016), np.maximum(0., .016-miss),
        error@direction, abs(error@side), sign*(error@side), distance, motion,
        reserve, gap, gap+reserve, np.sin(x), np.cos(x), np.sin(y), np.cos(y),
        np.cos(4*(x-y)), np.maximum(0., -gap-reserve), advance, abs(moved[:, 0]@side),
        turn[:, 0], turn[:, near], np.linalg.norm(moved[:, 1:], axis=-1).max(1),
        travel, ray@direction, abs(lever), sign*(ray@side), early*advance, early*drift,
        (error*radial).sum(1)/np.maximum(.01, miss), sign*lever,
        np.maximum(0., .006-advance)*np.clip((miss-.010)/.020, 0., 1.)))


def probabilities(model, features):
    z = ((features-model['mean'])/model['std']).clip(-3.5, 3.5)@model['w']+model['b']
    scale, bias = model['calibration']
    return 1./(1.+np.exp(-(scale*z+bias).clip(-35., 35.)))


def cost(model, state, origin, goal, commands, predicted, layout, remaining):
    """Bounded cost in metres. Reward joint success and discourage terminal undershoot."""
    f = features(state, origin, goal, commands, predicted, layout, remaining)
    joint, short = probabilities(model, f).T
    value = .016*(.5-joint)+.008*(short-.5)
    # Final contact is already ranked by detailed geometric goal and peak checks.
    return np.clip(value, -.012, .012)*(.25 if remaining == 1 else 1.)
