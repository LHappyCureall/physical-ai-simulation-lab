"""V41 target pose update in the pushing frame. NumPy only during control."""
from pathlib import Path
import numpy as np

from reach_lab import residual

DEFAULT = Path(__file__).resolve().parents[1]/'reference/refine/learning/weights.npz'
SCALES = np.array([.005, .005, np.deg2rad(7.)])
INPUTS, WIDTH = 25, 20
SHAPES = {'w': (INPUTS, WIDTH), 'b': (WIDTH,), 'v': (WIDTH, 3), 'c': (3,), 'gate': (3,)}


def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as z:
        model = dict(z)
    if (model.keys() != SHAPES.keys()
            or any(model[k].shape != shape or not np.isfinite(model[k]).all()
                   for k, shape in SHAPES.items())
            or np.any((model['gate'] < 0.) | (model['gate'] > 1.))):
        raise ValueError('Invalid refinement weights')
    return model


def frame(command):
    d = command[..., 2:4]-command[..., :2]
    length = np.linalg.norm(d, axis=-1)
    u = d/np.maximum(1.e-9, length[..., None])
    v = np.stack((-u[..., 1], u[..., 0]), -1)
    return length, u, v


def project(d, u, v):
    return (d*u).sum(-1), (d*v).sum(-1)


def features(start, command, end):
    """Command frame and a closest-neighbor summary from the forecast only."""
    length, u, v = frame(command)
    p, q = start[..., 0, :], end[..., 0, :]
    along, side = project(q[..., :2]-p[..., :2], u, v)
    lead, offset = project(command[..., :2]-p[..., :2], u, v)
    angle = residual.yaw(p)
    turn = residual.wrap(residual.yaw(q)-angle)
    heading = angle-np.arctan2(u[..., 1], u[..., 0])
    rel = end[..., 1:, :2]-q[..., None, :2]
    distance = np.linalg.norm(rel, axis=-1)
    j = distance.argmin(-1)
    def near(values):
        return np.where((j == 0)[..., None], values[..., 0, :], values[..., 1, :])
    gap, across = project(near(rel), u, v)
    neighbor = end[..., 1:, :2]-start[..., 1:, :2]
    nx, ny = project(near(neighbor), u, v)
    shift = np.linalg.norm(neighbor, axis=-1).max(-1)
    # Suppress innovations for fixed targets, including indirect obstacle pushes.
    activity = np.clip(np.hypot(along, side)/.005+abs(turn)/.15, 0., 1.)
    f = np.stack((along/.06, side/.025, turn/.5, abs(turn)/.5,
                  lead/.09, offset/.023, (lead+length-along)/.046,
                  (offset-side)/.024, length/.09, (command[..., 4]-.42)/.05,
                  u[..., 0], u[..., 1], np.sin(heading), np.cos(heading),
                  np.sin(heading+turn), np.cos(heading+turn),
                  np.sin(angle), np.cos(angle), nx/.015, ny/.015,
                  gap/.08, across/.08, (distance.min(-1)-.08)/.03,
                  shift/.015, np.abs(side)/.025), axis=-1)
    return f.clip(-3., 3.), activity[..., None], u, v


def local(model, f, activity):
    h = np.tanh(f@model['w']+model['b'])
    return np.tanh(h@model['v']+model['c'])*activity*SCALES*model['gate']


def update(model, start, command, end):
    f, activity, u, v = features(start, command, end)
    d = local(model, f, activity)
    return np.concatenate((u*d[..., :1]+v*d[..., 1:2], d[..., 2:]), -1)


def apply(model, state, origin, goal, commands, paths, layout):
    """Adjust the target's first forecast and carry that offset down the queue.

    The reference V40 endpoints already contain the V35 recurrent correction.
    No command or estimate after the first endpoint enters this innovation.
    """
    s, u, r = (np.asarray(a, dtype=float) for a in (state, commands, paths))
    if (s.shape != (3, 7) or r.ndim != 5 or not min(r.shape[:3]) or r.shape[3:] != (3, 7)
            or u.shape != (r.shape[0], r.shape[2], 5)
            or not all(np.isfinite(a).all() for a in (s, u, r)) or (u[..., 4] <= 0.).any()):
        raise ValueError('Incompatible or invalid refinement inputs')
    end = r[:, :, 0]
    start = np.broadcast_to(s, end.shape)
    cmd = np.broadcast_to(u[:, None, 0], (*r.shape[:2], 5))
    delta = update(model, start, cmd, end)
    result = r.copy()
    result[..., 0, :] = residual.apply(r[..., 0, :], delta[:, :, None])
    return result
