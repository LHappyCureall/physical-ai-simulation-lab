"""Bounded, recurrent pose correction on top of frozen V33 forecasts.

The tiny regressor can only change world XY and yaw at stroke boundaries.
It predicts an offset on the raw path and passes that offset to the next
residual update. The contact solver's trajectory stays unchanged.
"""
from pathlib import Path
import numpy as np


SCALE = np.array([.006, .006, np.deg2rad(6.)])
INPUTS, HIDDEN = 19, 12
GATES = (0., .25, .5, .75, 1.)
SHAPES = dict(w=(INPUTS+3, HIDDEN), b=(HIDDEN,), v=(HIDDEN, 3), c=(3,), gate=())
DEFAULT = Path(__file__).resolve().parents[1]/'reference/reach/residual/weights.npz'


def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as source:
        w = dict(source)
    if (set(w) != set(SHAPES) or any(w[k].shape != shape or not np.isfinite(w[k]).all()
                                     for k, shape in SHAPES.items()) or float(w['gate']) not in GATES):
        raise ValueError('Invalid V35 residual checkpoint')
    return w


def yaw(s):
    x, y, z, w = np.moveaxis(s[..., 3:7], -1, 0)
    return np.arctan2(2.*(w*z+x*y), 1.-2.*(y*y+z*z))


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def features(start, end, command):
    """A row per action and object using only pre-action and predicted poses."""
    # start, end [..., 3, 7], command [..., 5].
    angle = yaw(start)
    turn = wrap(yaw(end)-angle)
    d = end[..., :2]-start[..., :2]
    motion = np.linalg.norm(d, axis=-1)
    direction = command[..., 2:4]-command[..., :2]
    length = np.linalg.norm(direction, axis=-1)
    unit = direction/np.maximum(length[..., None], 1.e-8)
    # V34 mostly contains forward pushes. Avoid new innovations for unsupported
    # lateral/reverse strokes and do not introduce motion in stationary pieces.
    support = np.clip((unit[..., 0]-.60)/.20, 0., 1.)
    active = support[..., None]*np.clip(motion/.008+abs(turn)/.25, 0., 1.)
    delta = end[..., :2]-command[..., None, 2:4]
    neighbor = motion[..., 1:].max(-1)
    same = lambda x: np.broadcast_to(x[..., None], turn.shape)
    a = command[..., :2]-start[..., 0, :2]
    f = np.stack((np.broadcast_to(np.array([1., 0., 0.]), turn.shape),
                  d[..., 0]/.06, d[..., 1]/.03, turn/.5, np.cos(angle), np.sin(angle),
                  motion/.05, delta[..., 0]/.08, delta[..., 1]/.08,
                  same((command[..., 4]-.43)/.05), same(unit[..., 1]), same(length/.10),
                  same(a[..., 1]/.02), same(neighbor/.03),
                  same(turn[..., 0]/.5), same(d[..., 0, 0]/.06), same(d[..., 0, 1]/.03),
                  same(abs(turn[..., 0])/.5), abs(turn)/.5), axis=-1)
    return np.clip(f, -2., 2.), active[..., None]


def step(w, f, active, previous):
    """Convex interpolation bounds every update, including carried offsets."""
    x = np.concatenate((f, previous), axis=-1)
    hidden = np.tanh(x@w['w']+w['b'])
    innovation = np.tanh(hidden@w['v']+w['c'])
    return previous+active*(innovation-previous)


def apply(raw, delta):
    """Left-multiply a yaw change onto the full world-frame quaternion."""
    result = raw.astype(float, copy=True)
    result[..., :2] += delta[..., :2]
    s, c = np.sin(delta[..., 2]/2.), np.cos(delta[..., 2]/2.)
    x, y, z, w = np.moveaxis(raw[..., 3:], -1, 0)
    result[..., 3:] = np.stack((c*x-s*y, c*y+s*x, c*z+s*w, c*w-s*z), axis=-1)
    return result


def correct(weights, observed, origin, goal, queues, raw, *, extended=False):
    """Correct K queues under M hypotheses, without observing the next stroke.

    Origin and goal are accepted for the controller API. Conditioning on the
    goal could leak policy-specific correlations and is deliberately omitted.
    """
    s, u, r = (np.asarray(x, dtype=float) for x in (observed, queues, raw))
    if (s.shape != (3, 7) or u.ndim != 3 or u.shape[-1] != 5
            or u.shape[1] not in ((1, 2, 3, 4) if extended else (1, 2))
            or r.ndim != 5 or not r.shape[0] or not r.shape[1]
            or r.shape[0] != len(u) or r.shape[2:] != (u.shape[1], 3, 7)
            or not all(np.isfinite(x).all() for x in (s, u, r)) or (u[..., 4] <= 0.).any()):
        raise ValueError('Invalid V35 stroke or pose dimensions')
    if float(weights['gate']) == 0.:
        return r.copy()
    previous = np.zeros((*r.shape[:2], 3, 3))
    start = np.broadcast_to(s, r[:, :, 0].shape)
    residuals = []
    for k in range(u.shape[1]):
        end = r[:, :, k]
        cmd = np.broadcast_to(u[:, None, k], (*r.shape[:2], 5))
        f, active = features(start, end, cmd)
        previous = step(weights, f, active, previous)
        residuals.append(previous)
        start = end
    return apply(r, np.stack(residuals, axis=2)*SCALE*weights['gate'])
