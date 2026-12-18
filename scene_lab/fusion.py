"""Depth-only free-space carving in a fixed world grid, with Z=0 as the floor.

A surface return excludes space *before* it. Space behind the first hit stays
possible even when it is far from the observed surface. A one-camera volume
therefore includes the full occlusion shadow. Additional cameras can cut
through that shadow. This is a visual hull, not a claim of solid interiors.
"""

import numpy as np


_CHUNK = 128 * 1024


def _view(frame, first, pitch):
    """Prepare a grid-index projection and classify returns once per pixel."""
    rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth"])
    K, T = (np.asarray(frame[k], dtype=float) for k in ("K", "T"))
    if (depth.ndim != 2 or depth.dtype.kind != "f" or not depth.size
            or rgb.shape != depth.shape + (3,) or rgb.dtype != np.uint8):
        raise ValueError("Expected aligned HxWx3 uint8 RGB and HxW floating depth in meters")
    if (K.shape != (3, 3) or T.shape != (4, 4)
            or not np.isfinite(K).all() or not np.isfinite(T).all()
            or min(K[0, 0], K[1, 1]) <= 0 or K[1, 0] != 0
            or not np.allclose(K[2], (0, 0, 1)) or not np.allclose(T[3], (0, 0, 0, 1))
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(T[:3, :3]) <= 0):
        raise ValueError("Expected pinhole K and rigid camera-to-world T")
    R, eye = T[:3, :3], T[:3, 3]
    h, w = depth.shape
    # The ray has unit *camera Z*, not unit length. Use pixel centers for
    # back-projection, matching the half-open [i, i+1) projection bins below.
    a, b, c = (R @ np.linalg.inv(K))[2]
    dz = a*(np.arange(w)+.5) + b*(np.arange(h)[:, None]+.5) + c
    valid = np.isfinite(depth) & (depth > 0)
    above = valid & (eye[2] + dz*np.where(valid, depth, 0.) > .1*pitch)
    P = K @ R.T
    matrix = np.column_stack((pitch*P, P @ (first-eye)))
    return matrix, depth, above


def _observe(indices, view, tolerance):
    """Find projected grid indices with free-space evidence or surface support."""
    matrix, depth, above = view
    h, w = depth.shape
    i, j, k = indices
    # Explicit rows avoid a large homogeneous coordinate matrix.
    u, v, z = (a*i + b*j + c*k + d for a, b, c, d in matrix)
    hit = np.flatnonzero((z > 0) & (u >= 0) & (v >= 0) & (u < w*z) & (v < h*z))
    z = z[hit]
    col = np.minimum((u[hit]/z).astype(np.intp), w-1)
    row = np.minimum((v[hit]/z).astype(np.intp), h-1)
    # Nearest return avoids averaging foreground and floor across silhouettes.
    # +inf certifies a background ray. NaN and nonpositive depths abstain.
    free = depth[row, col] > z + tolerance
    return hit[free], hit[above[row, col]]


def carve(frames, origin, shape, pitch):
    """Return an XYZ bool grid from one or more registered RGB-D views.

    The world coordinate of index ijk is origin + (ijk + 0.5) * pitch.
    Depth is distance to image plane in meters. T maps CV coordinates
    (+X right, +Y down, +Z forward) to the world. K uses centers at i+0.5.
    Colors never determine occupancy. Supply [frame] for the one-view baseline.
    """
    origin = np.asarray(origin, dtype=float)
    shape = np.asarray(shape)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or shape.shape != (3,)
            or shape.dtype.kind not in "iu" or (shape <= 0).any()
            or not np.isscalar(pitch) or not np.isfinite(pitch) or pitch <= 0):
        raise ValueError("Expected finite XYZ origin, three positive counts and positive pitch")
    pitch = float(pitch)
    first = origin + .5*pitch
    views = [_view(f, first, pitch) for f in frames]
    if not views:
        raise ValueError("At least one view is required")
    # Leave a quarter of one voxel of axial slack at sampled surfaces. No
    # spatial filtering, hole filling or minimum component size is imposed.
    tolerance = .25*pitch
    volume = np.zeros(tuple(shape), dtype=bool)
    for start in range(0, volume.size, _CHUNK):
        ids = np.arange(start, min(start+_CHUNK, volume.size))
        ids = ids[first[2] + (ids % shape[2])*pitch > 0]
        supported = np.zeros(len(ids), dtype=bool)
        for view in views:
            if not len(ids):
                break
            free, evidence = _observe(np.unravel_index(ids, volume.shape), view, tolerance)
            supported[evidence] = True
            if len(free):
                keep = np.ones(len(ids), dtype=bool)
                keep[free] = False
                ids, supported = ids[keep], supported[keep]
        volume.flat[ids] = supported
    return volume
