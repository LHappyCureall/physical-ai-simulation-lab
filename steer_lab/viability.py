"""Likelihood of completing a placement after one possible push, conditioned on no prior breach."""
from pathlib import Path

import numpy as np

from pose_lab.geometry import CELL
from reach_lab.residual import yaw


DEFAULT = Path(__file__).resolve().parents[1]/'reference/steer/learning/weights.npz'
BASIC = ('distance', 'drift', 'remaining', 'distance_per_push')
NAMES = BASIC + ('cross', 'along', 'outside', 'center_clearance', 'travel_left', 'goal_gap',
                 'overlap_area_proxy', 'support_gap', 'support_after_move', 'budgeted_gap',
                 'sin_target', 'cos_target', 'sin_neighbor', 'cos_neighbor', 'off_axis',
                 'near_drift', 'jammed', 'relative_yaw')
WIDTH = len(NAMES)


def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as z:
        model = dict(z)
    shapes = {'w': (WIDTH,), 'b': (), 'mean': (WIDTH,), 'std': (WIDTH,)}
    if (model.keys() != shapes.keys() or (model['std'] <= 0).any()
            or any(model[k].shape != shape or not np.isfinite(model[k]).all()
                   for k, shape in shapes.items())):
        raise ValueError('Invalid continuation model')
    return model


def _clearance(poses, origin, goal, layout):
    """Goal placement shifted 7 mm away from whichever neighbor is closer.

    Test the tile pairs on all four separating axes. For the support-plane
    test allow the neighbor to move from reset by at most 20 mm. The second
    neighbor still enters the measured drift limit and the MPC solver.
    """
    n = len(poses)
    vectors = poses[:, 1:, :2]-goal
    j = 1+np.argmin(np.sum(vectors**2, -1), 1)
    ix = np.arange(n)
    toward = poses[ix, j, :2]-goal
    distance = np.linalg.norm(toward, axis=1)
    u = toward/np.maximum(1.e-9, distance[:, None])
    travel = np.clip(.020-((poses[ix, j, :2]-origin[j, :2])*u).sum(1), 0., .04)
    ang = yaw(poses)
    a, b = ang[:, 0], ang[ix, j]
    def axes(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.stack([c, s, -s, c], -1).reshape(n, 2, 2)
    p, q = axes(a), axes(b)
    half = .5*CELL
    target = layout[0]@p
    neighbors = np.stack([np.pad(x, ((0, 7-len(x)), (0, 0)), mode='edge') for x in layout[1:]])
    other = neighbors[j-1]@q
    sep = target[:, :, None, :]-other[:, None, :, :]-(toward+.007*u)[:, None, None, :]
    # All tiles are squares. The separating-axis half widths are identical.
    rel = a-b
    radius = half*(1.+abs(np.cos(rel))+abs(np.sin(rel)))
    # Each projection is a 2D dot product. Avoid constructing a four-axis tensor.
    def projected(ax):
        x = sep[..., 0]*ax[:, 0, 0, None, None]+sep[..., 1]*ax[:, 0, 1, None, None]
        y = sep[..., 0]*ax[:, 1, 0, None, None]+sep[..., 1]*ax[:, 1, 1, None, None]
        return np.maximum(abs(x), abs(y))
    gaps = np.maximum(projected(p), projected(q))-radius[:, None, None]
    gap = gaps.min((1, 2))
    overlap = np.maximum(0., -gaps).sum((1, 2))
    def support(cells, basis, direction):
        return ((cells*direction[:, None]).sum(-1).max(1)
                +half*np.abs((basis*direction[:, None]).sum(-1)).sum(1))
    plane = distance+.007-support(target, p, u)-support(other, q, -u)
    bearing = np.arctan2(u[:, 1], u[:, 0])
    return u, distance, travel, gap, overlap, plane, a-bearing, b-bearing


def features(poses, origin, goal, layout, remaining):
    s, reset, g = (np.asarray(v, dtype=float) for v in (poses, origin, goal))
    if (s.ndim != 3 or s.shape[1:] != (3, 7) or reset.shape != (3, 7) or g.shape != (2,)
            or len(layout) != 3 or not all(np.isfinite(x).all() for x in (s, reset, g))):
        raise ValueError('Expected N poses, three reset poses and an XY goal')
    steps = np.broadcast_to(np.asarray(remaining, float), (len(s),))
    if not (np.isfinite(steps).all() and ((steps >= 0) & (steps <= 5) & (steps == np.floor(steps))).all()):
        raise ValueError('Invalid remaining push count')
    e = g-s[:, 0, :2]
    length = np.linalg.norm(e, axis=1)
    drift = np.linalg.norm(s[:, 1:, :2]-reset[1:, :2], axis=2).max(1)
    v = g-reset[0, :2]
    v = v/max(np.linalg.norm(v), 1.e-9)
    u, dist, travel, gap, overlap, plane, a, b = _clearance(s, reset, g, layout)
    radial = (e*u).sum(1)
    return np.column_stack((length, drift, steps, length/np.maximum(1., steps),
                            abs(e@np.array([-v[1],v[0]])), e@v, radial, dist, travel, gap,
                            overlap, plane, plane+travel, gap/np.maximum(1., steps),
                            np.sin(a), np.cos(a), np.sin(b), np.cos(b),
                            radial/np.maximum(length, .01), np.maximum(drift-.015, 0.),
                            np.maximum(.018-dist+length*.5, 0.), np.cos(4*(a-b))))


def estimate(model, x):
    z = ((x-model['mean'])/model['std']).clip(-4., 4.)@model['w']+model['b']
    return 1./(1.+np.exp(-z.clip(-40., 40.)))


def predict(model, poses, origin, goal, layout, remaining):
    """Return N probabilities for a common remaining budget or N per-pose budgets."""
    x = features(poses, origin, goal, layout, remaining)
    p = estimate(model, x)
    p = np.where(x[:, 2] == 0, 0., p)
    p = np.where(x[:, 0] <= .010, 1., p)
    return np.where(x[:, 1] > .020, 0., p)
