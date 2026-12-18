"""Measure the two 30 mm square tags on a moving panel from a single RGB-D frame."""
import numpy as np
from scipy import ndimage


_SIDE = .030


def _centre(u, v, depth, K):
    # On a planar face, inverse axial depth is affine in image coordinates.
    # Fit it to the good returns, then recover the entire colour silhouette.
    uv = np.column_stack((u + .5, v + .5, np.ones(len(u))))
    rays = uv @ np.linalg.inv(K).T
    z = depth[v, u].astype(float)
    valid = np.isfinite(z) & (z > 0)
    if valid.sum() < max(12, .5*len(z)):
        return None
    valid &= np.abs(z - np.median(z[valid])) < _SIDE
    for _ in range(3):
        if valid.sum() < max(12, .5*len(z)):
            return None
        plane, _, rank, _ = np.linalg.lstsq(rays[valid], 1/z[valid], rcond=None)
        inv_z = rays @ plane
        if rank != 3 or inv_z.min() <= 0:
            return None
        valid &= np.abs(z - 1/inv_z) < .0015

    # A pixel covers z^3 * ||plane|| / (fx*fy) square metres on this plane.
    # Weight the centroid by surface area to correct for perspective.
    area = np.linalg.norm(plane) / (K[0, 0]*K[1, 1]*inv_z**3)
    if valid.sum() < .5*len(z) or not .65 < area.sum()/_SIDE**2 < 1.4:
        return None
    xyz = rays/inv_z[:, None]
    center = np.average(xyz, axis=0, weights=area)
    # Reject long streaks or irregular blobs with the right total area.
    cov = (xyz - center).T @ ((xyz - center)*area[:, None]) / area.sum()
    spans = np.sqrt(12*np.linalg.eigvalsh(cov)[1:].clip(min=0))
    if np.all((spans > .7*_SIDE) & (spans < 1.35*_SIDE)):
        return center


def _tag(mask, depth, K):
    labels, _ = ndimage.label(mask)
    candidates = []
    h, w = mask.shape
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        if rows.start == 0 or cols.start == 0 or rows.stop == h or cols.stop == w:
            continue  # image clipping would bias the centre
        v, u = np.nonzero(labels[rows, cols] == i)
        if len(u) >= 16:
            xyz = _centre(u + cols.start, v + rows.start, depth, K)
            if xyz is not None:
                candidates.append(xyz)
    return candidates[0] if len(candidates) == 1 else None


def detect(rgb, depth, K, T):
    """Return red and green face centres, shape (2,3), in world metres.

    Use axial depth and CV camera-to-world T (right, down, forward), with
    pixel centres at (u+.5, v+.5). Missing or ambiguous tags give NaN rows.
    """
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    K, T = np.asarray(K, float), np.asarray(T, float)
    if (rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8
            or depth.shape != rgb.shape[:2] or depth.dtype.kind != "f" or not depth.size):
        raise ValueError("Expected aligned uint8 RGB(A) and floating HxW depth in metres")
    if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all()
            or not np.isfinite(T).all() or min(K[0, 0], K[1, 1]) <= 0 or K[1, 0] != 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(T[:3, :3]) <= 0):
        raise ValueError("Expected pinhole K and rigid camera-to-world T")
    r, g, b = np.moveaxis(rgb[..., :3].astype(float), -1, 0)
    points = np.full((2, 3), np.nan)
    for i, (channel, other) in enumerate(((r, g), (g, r))):
        mask = (channel >= 55) & (np.maximum(other, b) < .67*channel)
        xyz = _tag(mask, depth, K)
        if xyz is not None:
            points[i] = T[:3, :3] @ xyz + T[:3, 3]
    return points
