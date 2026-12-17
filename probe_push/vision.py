"""Single yellow block tracker for calibrated overhead RGB-D.

Like the Franka air-hockey tracker, a missing frame produces no observation.
Here a measured top plane and the 100 x 80 mm footprint replace the puck
centroid, which would drift toward the visible side during an occlusion.
"""
import numpy as np


def _camera(K, world_from_camera):
    K, T = np.asarray(K, float), np.asarray(world_from_camera, float)
    if K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all():
        raise ValueError("Expected finite 3x3 intrinsics and a 4x4 camera pose")
    R, eye = T[:3, :3], T[:3, 3]
    if (min(K[0, 0], K[1, 1]) <= 0 or K[1, 0] != 0 or not np.allclose(K[2], [0, 0, 1])
            or not np.allclose(T[3], [0, 0, 0, 1]) or np.linalg.det(R) <= 0
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or R[2, 2] >= 0 or eye[2] <= .12):
        raise ValueError("Expected a pinhole camera looking down at the work surface")
    return eye, R @ np.linalg.inv(K), K @ R.T


def _bounds(xy, v):
    # Only the ends of each image row can be extreme on a planar rectangle.
    change = np.diff(v) != 0
    edge = xy[np.r_[True, change] | np.r_[change, True]]
    theta = np.arange(180) * np.pi / 360
    axes = np.column_stack((np.cos(theta), np.sin(theta)))
    perp = np.column_stack((-axes[:, 1], axes[:, 0]))
    widths = np.ptp(edge @ axes.T, axis=0)
    heights = np.ptp(edge @ perp.T, axis=0)
    angle = np.argmin(widths * heights)
    basis = np.stack((axes[angle], perp[angle]))
    uv = edge @ basis.T
    return basis, uv.min(0), uv.max(0)


def _blocked(depth, eye, project, height, basis, lo, hi, pitch):
    """Test for a closer surface or image boundary just outside each edge."""
    mid, half = (hi+lo) / 2, (hi-lo) / 2
    edge = np.empty((2, 2, 13, 2))
    for j in (0, 1):
        edge[j, :, :, j] = mid[j] + np.array([[-1], [1]]) * (half[j] + 2*pitch)
        edge[j, :, :, 1-j] = mid[1-j] + np.linspace(-.8, .8, 13)*half[1-j]
    xy = edge @ basis
    points = np.concatenate((xy, np.full((*xy.shape[:-1], 1), height)), axis=-1)
    image = (points - eye) @ project.T
    u, v = np.moveaxis(np.rint(image[..., :2] / image[..., 2:]).astype(int), -1, 0)
    h, w = depth.shape
    outside = (u < 0) | (u >= w) | (v < 0) | (v >= h)
    z = depth[v.clip(0, h-1), u.clip(0, w-1)]
    return (outside | ((z > 0) & (z < image[..., 2] - .003))).mean(2)


def locate(rgb, depth, K, world_from_camera):
    """Return top center x/y/z (m), pixel count and visible-area quality, or None.

    Pixel centers are integer (column, row). Depth is in metres along optical
    +Z, not range along a unit ray. Camera axes are right, down, forward.
    A foreground occluder may hide one edge. A truncated silhouette with no
    evidence about which side was hidden is rejected. Quality is a geometric
    coverage estimate, not a calibrated probability.
    """
    if rgb is None or depth is None:
        return None
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[..., 0]
    if (rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8
            or depth.shape != rgb.shape[:2] or depth.dtype.kind not in "fiu"):
        raise ValueError("Expected aligned uint8 RGB or RGBA and numeric HxW depth")
    eye, unproject, project = _camera(K, world_from_camera)
    r, g, b = np.moveaxis(rgb[..., :3].astype(np.float32), -1, 0)
    yellow = (r > 60) & (g > .52*r) & (g < 1.24*r) & (b < .72*np.minimum(r, g))
    v, u = np.nonzero(yellow & np.isfinite(depth) & (depth > 0))
    if len(u) < 24:
        return None
    rays = np.column_stack((u, v, np.ones(len(u)))) @ unproject.T
    z = eye[2] + depth[v, u]*rays[:, 2]
    keep = (np.abs(z-.12) <= .005) & (rays[:, 2] < -.1)
    if keep.sum() < 24:
        return None
    height = float(np.median(z[keep]))
    keep &= np.abs(z-height) <= .002
    # Remove isolated colour noise without joining distant yellow surfaces.
    mask = np.zeros(depth.shape, bool)
    mask[v[keep], u[keep]] = True
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(mask, 1), (3, 3))
    keep &= windows[v, u].sum((1, 2)) >= 4
    if keep.sum() < 24:
        return None
    rays = rays[keep]
    xy = eye[:2] + rays[:, :2] * ((height-eye[2]) / rays[:, 2:3])
    # Local image-to-plane Jacobian supplies the footprint of one pixel.
    ray = rays.mean(0)
    jac = (unproject[:2, :2] - np.outer(ray[:2]/ray[2], unproject[2, :2])) * ((height-eye[2])/ray[2])
    area = abs(np.linalg.det(jac))
    pitch = np.sqrt(area)
    coverage = len(xy)*area / (.10*.08)
    if not .40 <= coverage <= 1.20:
        return None
    basis, lo, hi = _bounds(xy, v[keep])
    span = hi - lo + pitch
    blocked = _blocked(depth, eye, project, height, basis, lo, hi, pitch)
    candidates = []
    for size in (np.array([.10, .08]), np.array([.08, .10])):
        gap = size - span
        if (gap < -2.5*pitch).any():
            continue
        center = (lo+hi) / 2
        for axis in np.flatnonzero(gap > 2.5*pitch):
            left, right = blocked[axis]
            if abs(left-right) < .50:
                break
            center[axis] += np.sign(right-left) * gap[axis] / 2
        else:
            candidates.append((np.linalg.norm(gap), center @ basis))
    if not candidates:
        return None
    _, center = min(candidates, key=lambda c: c[0])
    return dict(x=float(center[0]), y=float(center[1]), z=height, pixels=len(xy),
                quality=float(min(1., coverage)))
