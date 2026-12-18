"""Optional post hoc, framewise horizontal separation of compound pose forecasts.

The SAT audit is independent of this repair. This is a geometric correction,
not an impulse solver. No time history, reference poses or mass labels enter it.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, HEIGHT
from pose_lab.physx import HALF


BOX = np.array([CELL, CELL, HEIGHT])/2
TRIGGER = .0005
CLEARANCE = .0001
SWEEPS = 5
DIRECTIONS = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.],
                       [1., 1.], [-1., -1.], [1., -1.], [-1., 1.]])
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=-1, keepdims=True)


def _sat(a, b, delta):
    """One set of SAT axes per compound pair, shared across its tile pairs."""
    u, v = a.swapaxes(-2, -1), b.swapaxes(-2, -1)
    edges = np.cross(u[:, :, None], v[:, None, :]).reshape(-1, 9, 3)
    axes = np.concatenate((u, v, edges), 1)
    length = np.linalg.norm(axes, axis=-1)
    good = length > 1.e-12
    axes /= np.where(good, length, 1.)[..., None]
    radius = (np.abs(axes @ a)+np.abs(axes @ b)) @ BOX
    radius[~good] = np.inf
    projection = delta.reshape(len(a), -1, 3) @ axes.swapaxes(-2, -1)
    active = (radius[:, None]-np.abs(projection)).min(-1).max(-1) > TRIGGER
    return active, axes, radius, projection


def _exit(axes, radius, projection, directions):
    # For each tile pair, intersect the 15 intervals
    # |projection + t * axis.dot(direction)| < radius + clearance.
    # Then find the first gap in the union across all tile pairs. Counting
    # just the initially intersecting tiles can push a piece into its neighbor.
    slope = directions @ axes[..., :2].swapaxes(-2, -1)
    moving = np.abs(slope) > 1.e-12
    inv = np.divide(1., slope, out=np.zeros_like(slope), where=moving)
    t = -projection[:, None]*inv[:, :, None]
    span = (radius+CLEARANCE)[:, None]/np.where(moving, np.abs(slope), 1.)
    # Stationary separating axes invalidate the whole interval. Others impose
    # no bound. Parallel edge pairs have infinite radius and never separate.
    stationary = (~moving).astype(float) @ (np.abs(projection) >= (radius+CLEARANCE)[:, None]).swapaxes(-2, -1).astype(float)
    span[~moving] = np.inf
    lo = (t-span[:, :, None]).max(-1)
    hi = (t+span[:, :, None]).min(-1)
    keep = (stationary == 0) & (hi > np.maximum(lo, 0.))
    lo = np.where(keep, lo, np.inf)
    order = np.argsort(lo, axis=-1)
    start = np.take_along_axis(lo, order, axis=-1)
    end = np.maximum.accumulate(np.take_along_axis(np.where(keep, hi, 0.), order, axis=-1), axis=-1)
    first_gap = np.where(start[..., 1:] > end[..., :-1], end[..., :-1], np.inf)
    return np.minimum(end[..., -1], first_gap.min(-1, initial=np.inf))


def _room(x, low, high, d):
    """Maximum distance each body may move before any tile crosses a wall."""
    bounds = np.where(d > 0, high[:, None]-x[:, None], low[:, None]-x[:, None])
    return np.divide(bounds, d, out=np.full_like(bounds, np.inf), where=np.abs(d) > 1.e-12).min(-1).clip(min=0.)


def _step(x, y, a, b, proj, lo_a, hi_a, lo_b, hi_b, ma, mb):
    axes, radius = a, b
    line = x-y
    length = np.linalg.norm(line, axis=-1, keepdims=True)
    line = np.where(length > 1.e-10, line/length.clip(min=1.e-10), DIRECTIONS[0])
    choices = np.broadcast_to(DIRECTIONS, (len(x), *DIRECTIONS.shape))
    d = np.concatenate((line[:, None], choices), axis=1)
    dist = _exit(axes, radius, proj, d)
    room_a = _room(x, lo_a, hi_a, d)
    room_b = _room(y, lo_b, hi_b, -d)
    # Minimize ma*da^2 + mb*db^2 with da+db=dist along this ray. A wall
    # can force the other body to take the remainder of the displacement.
    da = np.clip(dist*mb/(ma+mb), np.maximum(0., dist-room_b), room_a)
    db = dist-da
    cost = np.where(dist <= room_a+room_b, ma*da**2+mb*db**2, np.inf)
    row = np.arange(len(x))
    best = cost.argmin(-1)
    unit = d[row, best]*np.isfinite(cost[row, best])[:, None]
    return unit*da[row, best, None], -unit*db[row, best, None]


def repair(poses, layout, mass):
    """Return [B,L,N,7] poses. Input masses [B,N] are inferred in kg."""
    poses, mass = np.asarray(poses), np.asarray(mass, dtype=float)
    if (poses.ndim != 4 or poses.shape[-2:] != (len(layout), 7) or poses.dtype.kind != 'f'
            or not np.isfinite(poses).all() or mass.shape != (len(poses), len(layout))
            or not np.isfinite(mass).all() or np.any(mass <= 0)):
        raise ValueError('Expected finite poses and positive per-world masses')
    batch, steps, n = poses.shape[:3]
    state = poses.reshape(-1, n, 7)
    xyz = state[..., :3].astype(float)
    masses = np.repeat(mass, steps, axis=0)
    rot = Rotation.from_quat(state[..., 3:].reshape(-1, 4)).as_matrix().reshape(-1, n, 3, 3)
    extent = np.abs(rot) @ BOX
    centers = []
    lower, upper = np.empty_like(xyz), np.empty_like(xyz)
    for i, cells in enumerate(layout):
        cells = np.asarray(cells, dtype=float)
        if (cells.ndim != 2 or cells.shape[1] != 2 or not 1 <= len(cells) <= 7
                or not np.isfinite(cells).all()):
            raise ValueError('Expected 1 to 7 finite tile offsets per body')
        c = cells @ rot[:, i, :, :2].swapaxes(-2, -1)
        centers.append(c)
        lower[:, i] = c.min(1)-extent[:, i]
        upper[:, i] = c.max(1)+extent[:, i]
    low, high = -HALF-lower[..., :2], HALF-upper[..., :2]
    np.clip(xyz[..., :2], low, high, out=xyz[..., :2])
    pairs = list(zip(*np.triu_indices(n, 1)))
    for _ in range(SWEEPS):
        moved = False
        for i, j in pairs:
            rel = xyz[:, i]-xyz[:, j]
            # World-axis box rejection is conservative for oriented tiles.
            near = ((rel < upper[:, j]-lower[:, i]) & (rel > lower[:, j]-upper[:, i])).all(-1)
            frames = np.flatnonzero(near)
            for start in range(0, len(frames), 192):
                k = frames[start:start+192]
                delta = rel[k, None, None]+centers[i][k, :, None]-centers[j][k, None, :]
                hit, axes, radius, proj = _sat(rot[k, i], rot[k, j], delta)
                if not hit.any():
                    continue
                k = k[hit]
                da, db = _step(xyz[k, i, :2], xyz[k, j, :2], axes[hit], radius[hit], proj[hit],
                               low[k, i], high[k, i], low[k, j], high[k, j],
                               masses[k, i, None], masses[k, j, None])
                xyz[k, i, :2] += da
                xyz[k, j, :2] += db
                moved = True
        if not moved:
            break
        pairs.reverse()
    out = poses.copy()
    out[..., :2] = np.clip(xyz[..., :2], low, high).reshape(batch, steps, n, 2)
    return out
