"""Causal RGB-D feedback for the calibrated Franka sphere arena.

Pixel centers are integer (column, row). Depth is optical-axis distance in
metres. T transforms right/down/forward camera coordinates into the world.
"""
import numpy as np


def _chroma(rgb):
    """Direction away from grey, insensitive to uniform highlights and shading."""
    c = rgb-rgb.mean(axis=-1, keepdims=True)
    return c/np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-8)


def _fit(points, height, radius, minimum):
    """Fit the center to visible 3D surface patches with known vertical axis."""
    if len(points) < minimum:
        return np.nan
    origin = np.median(points[:, :2], axis=0)
    xy = (points[:, :2]-origin)/radius
    dz = (points[:, 2]-height)/radius
    keep = ((xy*xy).sum(1) < 1.9**2) & (abs(dz) < 1.05)
    xy, dz = xy[keep], dz[keep]
    if len(xy) < minimum or np.ptp(dz) < .14:
        return np.nan
    # ||p-c||² = R². Fit the intercept too, allowing for a faceted sphere
    # whose visible surface falls slightly inside its nominal collision hull.
    design = np.column_stack((2*xy, np.ones(len(xy))))
    y = (xy*xy).sum(1)+dz**2
    w = np.ones(len(xy))
    for scale in (.25, .10, .05, .05):
        coef, _, rank, _ = np.linalg.lstsq(design*w[:, None], y*w, rcond=None)
        if rank < 3:
            return np.nan
        err = y-design@coef
        w = 1/np.sqrt(1+(err/scale)**2)
    effective_r2 = coef[2]+coef[:2]@coef[:2]
    if not .85 < effective_r2 < 1.1 or np.count_nonzero(abs(err) < .12) < minimum:
        return np.nan
    return origin+radius*coef[:2]


def locate(rgb, depth, K, T, center, z, attrs, palette):
    """Return [object, 2] local XY in metres, with NaN for unavailable objects."""
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    K, T = np.asarray(K, float), np.asarray(T, float)
    center, attrs, palette = map(np.asarray, (center, attrs, palette))
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if (rgb.ndim != 3 or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8
            or depth.shape != rgb.shape[:2] or depth.dtype.kind not in 'fiu'):
        raise ValueError('Expected aligned uint8 RGB and optical-axis depth')
    if (attrs.ndim != 2 or attrs.shape[1] != 3 or not len(attrs) or center.shape != (2,)
            or palette.shape != (len(attrs), 3) or np.any(attrs[:, 1] <= 0)
            or np.any(palette < 0) or np.any(np.ptp(palette, axis=1) == 0)
            or not all(np.isfinite(x).all() for x in (attrs, palette, center, z, K, T))):
        raise ValueError('Expected positive sphere radii, distinct paint and finite calibration')
    radii = attrs[:, 1].astype(float)
    heights = np.broadcast_to(np.asarray(z, float), radii.shape)
    if (K.shape != (3, 3) or T.shape != (4, 4) or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T@T[:3, :3], np.eye(3), atol=1e-5)
            or T[2, 2] >= 0 or T[2, 3] <= max(heights+radii)):
        raise ValueError('Expected a calibrated downward-looking pinhole camera')
    eye, rays = T[:3, 3], T[:3, :3]@np.linalg.inv(K)
    h, w = depth.shape
    dz = rays[2, 2]
    if rays[2, 0] or rays[2, 1]:
        dz = dz+rays[2, 0]*np.arange(w)+rays[2, 1]*np.arange(h)[:, None]
    height = eye[2]+dz*depth
    v, u = np.where((height > min(heights-.25*radii)) & (height < max(heights+1.05*radii))
                    & np.isfinite(depth) & (depth > 0))
    colors = rgb[v, u, :3].astype(float)
    affinity = _chroma(colors) @ _chroma(palette**(1/2.2)).T
    keep = (np.ptp(colors, axis=1) > 25) & (affinity.max(1) > .90)
    labels = affinity[keep].argmax(1)
    v, u = v[keep], u[keep]
    xyz = eye + (np.column_stack((u, v, np.ones(len(u))))@rays.T)*depth[v, u, None]
    area = np.pi*K[0, 0]*K[1, 1]*(radii/(eye[2]-heights))**2
    out = np.full((len(attrs), 2), np.nan)
    for i, r in enumerate(radii):
        out[i] = _fit(xyz[labels == i], heights[i], r, max(24, .12*area[i]))
    return out-center


def observe(rgb, depth, ticks, hz, K, T, center, z, attrs, palette):
    """Return [frame, object, XY VX VY] and a mask for full measurements.

    Reacquisition after occlusion needs two consecutive detections for velocity.
    Longer intervals than 50 ms break the 30 Hz track. No interpolation across
    gaps, future frames, object velocities or simulator poses enter the fit.
    """
    ticks = np.asarray(ticks, float)
    if (ticks.shape != (len(rgb),) or len(depth) != len(rgb) or not np.isfinite(ticks).all()
            or not np.isfinite(hz) or hz <= 0 or (np.diff(ticks) <= 0).any()):
        raise ValueError('Expected one increasing camera tick per RGB-D frame')
    state = np.full((len(ticks), len(attrs), 4), np.nan)
    for k in range(len(ticks)):
        state[k, :, :2] = locate(rgb[k], depth[k], K, T, center, z, attrs, palette)
    dt = np.diff(ticks)/hz
    v = np.diff(state[..., :2], axis=0)/dt[:, None, None]
    v[dt > .05] = np.nan
    state[1:, :, 2:] = v
    # Average two intervals for noise suppression, keeping just the latest
    # secant when a reversal or contact changes the measured velocity.
    smooth = np.linalg.norm(np.diff(v, axis=0), axis=-1) < .035
    long = (state[2:, :, :2]-state[:-2, :, :2])/(dt[1:]+dt[:-1])[:, None, None]
    state[2:, :, 2:] = np.where(smooth[..., None], long, v[1:])
    return state, np.isfinite(state).all(-1)
