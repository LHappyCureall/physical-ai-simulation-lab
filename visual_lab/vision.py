"""Calibrated RGB-D footprints for the four tabletop objects in spec.SHAPES."""
import numpy as np

from .spec import SHAPES


TOP = .120
_ANGLES = np.deg2rad(np.arange(-90, 90, 2.))
_AXES = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_NEIGHBORS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1],
                       [-1, -1], [-1, 1], [1, -1], [1, 1]])


def _camera(K, T):
    K, T = np.asarray(K, float), np.asarray(T, float)
    if (K.shape != (3, 3) or T.shape != (4, 4)
            or not np.isfinite(K).all() or not np.isfinite(T).all()):
        raise ValueError("Expected finite 3x3 intrinsics and a 4x4 camera pose")
    R, eye = T[:3, :3], T[:3, 3]
    if (min(K[0, 0], K[1, 1]) <= 0 or K[1, 0] != 0 or not np.allclose(K[2], [0, 0, 1])
            or not np.allclose(T[3], [0, 0, 0, 1]) or np.linalg.det(R) <= 0
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or R[2, 2] >= 0 or eye[2] <= TOP):
        raise ValueError("Expected a pinhole camera above the tabletop looking down")
    return eye, R @ np.linalg.inv(K)


def _colours(rgb):
    """Saturated RGB identities in display space, independent of brightness."""
    r, g, b = rgb[:, :3].astype(np.float32).T
    label = np.zeros(len(rgb), np.uint8)
    label[(r > 60) & (g >= .68*r) & (g < 1.22*r) & (b < .78*np.minimum(r, g))] = 1
    label[(r > 60) & (g < .58*r) & (b < .75*r)] = 2
    label[(g > 60) & (r < .76*g) & (b < .85*g)] = 3
    label[(b > 60) & (r > .47*b) & (r < 1.08*b) & (g < .82*r)] = 4
    return label


def _disc(edge, radius, pitch):
    """Fit the known radius to the visible arc, including after a side is hidden."""
    center = edge.mean(0)
    for scale in (radius, 3*pitch, pitch, pitch):
        d = edge - center
        length = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        residual = length - radius
        J = d / length[:, None]
        weighted = J.T / (1 + (residual/scale)**2)
        center += np.linalg.solve(weighted @ J, weighted @ residual)
    return center, 0., np.linalg.norm(edge-center, axis=1) - radius


def _box(edge, hx, hy, pitch):
    """Search rectangle orientations, then refine against the visible side lines."""
    center = edge.mean(0)
    points = edge - center
    # A square has only 90 degrees of distinct orientations.
    axes = _AXES[:, :45] if hx == hy else _AXES
    u = points @ axes
    v = points @ np.stack((-axes[1], axes[0]))

    def anchor(q, half):
        lo, hi = q.min(0), q.max(0)
        # If one complete edge is hidden, anchor to the supported opposite one.
        support = ((q-lo < pitch).sum(0) - (hi-q < pitch).sum(0))
        gap = 2*half - (hi-lo)
        return (lo+hi)/2 + np.where(gap > 2*pitch, np.sign(support)*gap/2, 0.)

    cx, cy = anchor(u, hx), anchor(v, hy)
    error = np.maximum(abs(u-cx)-hx, abs(v-cy)-hy)
    best = np.argmin(np.minimum(abs(error), 5*pitch).mean(0))
    yaw = _ANGLES[best]
    c, s = axes[:, best]
    center += [c*cx[best]-s*cy[best], s*cx[best]+c*cy[best]]
    for _ in range(3):
        c, s = np.cos(yaw), np.sin(yaw)
        basis = np.array([[c, s], [-s, c]])
        x, y = (edge-center).T
        u, v = c*x+s*y, -s*x+c*y
        on_x = abs(u)-hx > abs(v)-hy
        # First-order displacements along the active side normals in local axes.
        J = np.column_stack((on_x, ~on_x, np.where(on_x, -v, u)))
        residual = np.where(on_x, u-np.sign(u)*hx, v-np.sign(v)*hy)
        weighted = J.T / (1 + (residual/pitch)**2)
        delta = np.linalg.solve(weighted @ J, weighted @ residual)
        center += delta[:2] @ basis
        yaw += delta[2]
    period = np.pi/2 if hx == hy else np.pi
    yaw = (yaw + period/2) % period - period/2
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = ((edge-center) @ np.array([[c, -s], [s, c]])).T
    return center, yaw, np.maximum(abs(u)-hx, abs(v)-hy)


def locate(rgb, depth, K, T):
    """Return [world x, world y, yaw, coverage] in metres and radians per colour.

    Rows are yellow rectangle, red disc, green square and purple disc.
    Missing rows are [NaN, NaN, NaN, 0]. Yaw wraps at ±π/2 for the rectangle
    and ±π/4 for the square. A visible disc has zero yaw by convention.
    Depth is optical-axis distance in metres. T takes right/down/forward
    camera coordinates to the world, with integer image pixel centers.
    """
    out = np.full((len(SHAPES), 4), np.nan)
    out[:, 3] = 0
    if rgb is None or depth is None:
        return out
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if (rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8
            or depth.shape != rgb.shape[:2] or depth.dtype.kind not in "fiu"):
        raise ValueError("Expected aligned uint8 RGB or RGBA and numeric HxW depth")
    eye, rays = _camera(K, T)
    h, w = depth.shape
    # Reject the table and closer surfaces before processing RGB.
    dz = rays[2, 2]
    if rays[2, 0] or rays[2, 1]:
        dz = dz + rays[2, 0]*np.arange(w) + rays[2, 1]*np.arange(h)[:, None]
    height = eye[2] + depth*dz
    v, u = np.nonzero((abs(height-TOP) <= .002) & (depth > 0))
    if len(u) < 24:
        return out
    labels = _colours(rgb[v, u])
    coloured = labels != 0
    v, u, labels = v[coloured], u[coloured], labels[coloured]
    if len(u) < 24:
        return out
    mask = np.zeros((h+2, w+2), np.uint8)
    mask[v+1, u+1] = labels
    du, dv = _NEIGHBORS.T
    near = mask[v[:, None]+1+dv, u[:, None]+1+du]
    same = near == labels[:, None]
    keep = same.sum(1) >= 3
    # A transition to a nearer surface is an occlusion boundary, not a shape
    # boundary. Fit only midpoint samples of the remaining pixel transitions.
    idx, k = np.nonzero(keep[:, None] & ~same[:, :4])
    vn, un = v[idx]+dv[k], u[idx]+du[k]
    inside = (vn >= 0) & (vn < h) & (un >= 0) & (un < w)
    idx, k, vn, un = (a[inside] for a in (idx, k, vn, un))
    neighbor_depth = depth[vn, un]
    unknown = (neighbor_depth <= 0) | ~np.isfinite(neighbor_depth)
    visible = (height[vn, un] < TOP-.001) | (near[idx, k] != 0)
    # A blank background may have no depth return. Only use its RGB boundary
    # when it changes identity, so isolated depth holes do not create edges.
    if unknown.any():
        visible[unknown] = _colours(rgb[vn[unknown], un[unknown]]) != labels[idx[unknown]]
    idx, k = idx[visible], k[visible]
    pixels = np.column_stack((u[idx]+.5*du[k], v[idx]+.5*dv[k], np.ones(len(idx))))
    directions = pixels @ rays.T
    xy = eye[:2] + directions[:, :2] * ((TOP-eye[2])/directions[:, 2:3])
    area_scale = abs(np.linalg.det(rays)) * (eye[2]-TOP)**2
    for i, (box, hx, hy) in enumerate(SHAPES):
        count = np.count_nonzero(keep & (labels == i+1))
        select = labels[idx] == i+1
        if count < 24 or select.sum() < 12:
            continue
        # The image-to-plane Jacobian supplies the local area of one pixel.
        pixel_area = area_scale / abs(directions[select, 2].mean())**3
        pitch = np.sqrt(pixel_area)
        coverage = count*pixel_area / (4*hx*hy if box else np.pi*hx**2)
        if not .35 <= coverage <= 1.3:
            continue
        edge = xy[select]
        # Blended colours at contact can produce small islands on another
        # object. Remove remote points only when the footprint is too wide.
        radius = np.hypot(hx, hy) if box else hx
        if np.ptp(edge, axis=0).max() > 2*radius+2*pitch:
            distance = np.linalg.norm(edge-np.median(edge, axis=0), axis=1)
            edge = edge[distance < 1.65*radius]
            if len(edge) < 12:
                continue
        try:
            if box:
                center, angle, residual = _box(edge, hx, hy, pitch)
            else:
                center, angle, residual = _disc(edge, hx, pitch)
        except np.linalg.LinAlgError:
            continue
        support = (abs(residual) < 1.3*pitch).mean()
        if support >= .75:
            out[i] = *center, angle, min(coverage, 1.)*support
    return out
