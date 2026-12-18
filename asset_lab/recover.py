"""Fit one upright instance per workshop template from calibrated RGB-D.

The floor is z=0. All three footprints are axis aligned and separated along
world X. The camera sees the upper edges of each body. Only depth supplies
geometry, so the fit also works when all surfaces have the same paint.
"""
import numpy as np


def _points(frame):
    rgb, d = np.asarray(frame["rgb"]), np.asarray(frame["depth"])
    K, T = (np.asarray(frame[key], dtype=float) for key in ("K", "T"))
    if (d.ndim != 2 or d.dtype.kind != "f" or rgb.shape != (*d.shape, 3)
            or rgb.dtype != np.uint8):
        raise ValueError("Expected aligned HxWx3 uint8 RGB and HxW floating point depth")
    if (K.shape != (3, 3) or T.shape != (4, 4)
            or not np.isfinite(K).all() or not np.isfinite(T).all()
            or min(K[0, 0], K[1, 1]) <= 0 or K[1, 0] != 0
            or not np.allclose(K[2], (0, 0, 1))
            or not np.allclose(T[3], (0, 0, 0, 1))
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(T[:3, :3]) <= 0 or T[2, 3] <= 0):
        raise ValueError("Expected pinhole intrinsics and a CV camera-to-world pose above Z=0")

    # The sensor reports optical-axis depth. Keep the ray's camera Z equal to
    # one and discard the floor before allocating the full point cloud.
    eye, rays = T[:3, 3], T[:3, :3] @ np.linalg.inv(K)
    h, w = d.shape
    dz = rays[2, 0]*(np.arange(w)+.5) + rays[2, 1]*(np.arange(h)[:, None]+.5) + rays[2, 2]
    valid = (dz < 0) & np.isfinite(d) & (d > 0)
    depth = np.where(valid, d, 0.)
    v, u = np.nonzero(valid & (eye[2] + dz*depth > .010))
    pixels = np.column_stack((u+.5, v+.5, np.ones(len(u))))
    return eye + (pixels @ rays.T)*depth[v, u, None]


def _groups(points):
    # Ignore isolated returns in gaps. Bridge empty bins narrower than 10 cm,
    # well below the 22 cm minimum inter-object gap in this setup.
    bins = np.floor(points[:, 0]/.02)
    occupied, counts = np.unique(bins, return_counts=True)
    dense = occupied[counts >= max(4, len(points)*.0005)]
    spans = [g for g in np.split(dense, np.flatnonzero(np.diff(dense) > 5)+1) if len(g) >= 5]
    if len(spans) != 3:
        raise ValueError(f"Expected three supported X intervals, found {len(spans)}")
    for span in spans:
        group = points[(bins >= span[0]-1) & (bins <= span[-1]+1)]
        if len(group) < 60:
            raise ValueError("Insufficient depth evidence for a footprint")
        yield group


def _measure(p):
    # Each shape has a level top (the rim for the open crate). Estimate the
    # height from inliers around the upper percentile, ignoring stray returns.
    z = p[:, 2]
    high = np.quantile(z, .99)
    crown = np.abs(z-high) < .006
    if crown.sum() < 20:
        raise ValueError("A supported horizontal top surface is required")
    height = float(np.median(z[crown]))
    # The full silhouette includes vertical sides and thin overhangs. Trim
    # at least two outliers per side, preserving narrow edges in oblique views.
    trim = max(.00025, 2/(len(p)-1))
    lo, hi = np.quantile(p[:, :2], [trim, 1-trim], axis=0)
    center, size = (lo+hi)/2, hi-lo
    if min(*size, height) <= .1:
        raise ValueError("Degenerate workshop body")
    return dict(width=float(size[0]), depth=float(size[1]), height=height,
                x=float(center[0]), y=float(center[1]))


def fit(frames):
    """Return SI catalog dimensions and floor centers in increasing height order.

    Every frame provides rgb, depth in meters, K and T. T maps camera coordinates
    (right, down, forward) to world coordinates. Pixel centers are at i+0.5.
    Height ranking supplies the category prior, independent of the order in X.
    """
    views = [_points(f) for f in frames]
    if not views:
        raise ValueError("No camera observations")
    bodies = [_measure(p) for p in _groups(np.concatenate(views))]
    bodies.sort(key=lambda b: b["height"])
    return [dict(kind=kind, **body)
            for kind, body in zip(("crate", "worktable", "shelving"), bodies)]
