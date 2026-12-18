"""Calibrated silhouette projection and held-out mask IoU for an XYZ grid."""

from itertools import product

import numpy as np
from scipy.ndimage import binary_erosion


_FLOOR = .01  # meters above the ground
_CORNERS = np.array(list(product((0., 1.), repeat=3)))
_EPS = 1e-8  # inclusive boundary in pixel or voxel units
_BATCH = 262144


def _camera(frame):
    # Projection needs the image shape and calibration only.
    h, w = np.shape(frame["depth"])
    K, T = (np.asarray(frame[key], dtype=float) for key in ("K", "T"))
    if (K.shape != (3, 3) or T.shape != (4, 4) or min(h, w) <= 0
            or not np.isfinite(K).all() or not np.isfinite(T).all()
            or min(K[0, 0], K[1, 1]) <= 0 or K[1, 0] != 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(T[:3, :3]) <= 0):
        raise ValueError("Expected a pinhole K, CV camera-to-world T and nonempty HxW image")
    return h, w, T[:3, 3], K @ T[:3, :3].T


def _windows(cells, projection, h, w):
    """Bounding pixel windows of unit cubes in eye-relative grid coordinates."""
    # An ordinary pinhole projection reaches its extrema at the eight corners
    # when the entire cell is in front of the camera. A near-plane crossing
    # instead gets a conservative full-frame window, then the same ray test.
    x, y, z = (a*cells[:, 0] + b*cells[:, 1] + c*cells[:, 2] for a, b, c in projection)
    offsets = _CORNERS @ projection.T
    front = z + offsets[:, 2].min() > 0
    behind = z + offsets[:, 2].max() <= 0
    left, top = np.full(len(z), np.inf), np.full(len(z), np.inf)
    right, bottom = -left, -top
    for dx, dy, dz in offsets:
        inv = 1. / np.where(front, z+dz, 1.)
        u, v = (x+dx)*inv, (y+dy)*inv
        left, right = np.minimum(left, u), np.maximum(right, u)
        top, bottom = np.minimum(top, v), np.maximum(bottom, v)

    def extent(lo, hi, bound):
        start = np.ceil(lo-.5-_EPS).clip(0, bound).astype(np.intp)
        end = (np.floor(hi-.5+_EPS)+1).clip(0, bound).astype(np.intp)
        start[~front], end[~front] = 0, bound
        end[behind] = 0
        return start, end-start

    x0, nx = extent(left, right, w)
    y0, ny = extent(top, bottom, h)
    return x0, y0, nx, nx*ny


def _draw(cells, projection, mask):
    h, w = mask.shape
    x0, y0, nx, count = _windows(cells, projection, h, w)
    ends = np.cumsum(count)
    rays = np.linalg.inv(projection)
    for start in range(0, int(ends[-1]), _BATCH):
        # Index pairs (cell, candidate pixel) without a dense raster per cell.
        sample = np.arange(start, min(start+_BATCH, ends[-1]))
        idx = np.searchsorted(ends, sample, side="right")
        local = sample - ends[idx] + count[idx]
        u, v = x0[idx] + local % nx[idx], y0[idx] + local // nx[idx]

        # A ray hits a cell if its X, Y and Z slab intervals overlap in front
        # of the lens. This removes empty corners of projected rectangles.
        near, far = 0., np.inf
        for axis, (a, b, c) in enumerate(rays):
            direction = a*(u+.5) + b*(v+.5) + c
            lo = cells[idx, axis]
            parallel = direction == 0
            inv = 1. / np.where(parallel, 1., direction)
            t1, t2 = lo*inv, (lo+1)*inv
            near = np.maximum(near, np.where(parallel, -np.inf, np.minimum(t1, t2)))
            outside = (lo > 0) | (lo < -1)
            limit = np.where(outside, -np.inf, np.inf)
            far = np.minimum(far, np.where(parallel, limit, np.maximum(t1, t2)))
        hit = (far > 0) & (near <= far+_EPS)
        mask[v[hit], u[hit]] = True


def silhouette(grid, frame, origin, pitch):
    """Project the union of closed voxels whose center lies above 1 cm.

    The origin is the minimum corner of the XYZ grid. Rays go through pixel
    centers (u + 0.5, v + 0.5). The output is a boolean HxW image.
    """
    h, w, eye, projection = _camera(frame)
    grid, origin = np.asarray(grid), np.asarray(origin, dtype=float)
    if (grid.ndim != 3 or grid.dtype != bool or origin.shape != (3,)
            or not np.isfinite(origin).all() or not np.isfinite(pitch) or pitch <= 0):
        raise ValueError("Expected a boolean XYZ grid, finite origin and positive pitch")
    solid = grid & (origin[2] + (np.arange(grid.shape[2])+.5)*pitch > _FLOOR)
    # Every hitting ray enters or exits through the boundary. Removing the
    # six-neighbor interior reduces projection work while preserving holes.
    boundary = solid & ~binary_erosion(solid)
    mask = np.zeros((h, w), dtype=bool)
    cells = np.argwhere(boundary) - (eye-origin)/pitch
    for start in range(0, len(cells), 65536):
        _draw(cells[start:start+65536], projection, mask)
    return mask


def held_iou(grid, frames, origin, pitch):
    """Unweighted mean per-view silhouette IoU. Two empty masks match exactly."""
    scores = []
    for frame in frames:
        predicted = silhouette(grid, frame, origin, pitch)
        h, w, eye, projection = _camera(frame)
        a, b, c = np.linalg.inv(projection)[2]
        dz = a*(np.arange(w)+.5) + b*(np.arange(h)[:, None]+.5) + c
        depth = np.asarray(frame["depth"])
        valid = (depth > 0) & np.isfinite(depth)
        target = valid & (eye[2] + dz*np.where(valid, depth, 0.) > _FLOOR)
        union = np.count_nonzero(predicted | target)
        scores.append(np.count_nonzero(predicted & target)/union if union else 1.)
    if not scores:
        raise ValueError("At least one evaluation camera is required")
    return float(np.mean(scores))
