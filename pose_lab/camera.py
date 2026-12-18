"""Single-frame RGB-D registration of the three painted tabletop polyominoes.

The calibrated overhead camera must see most of each body's original top face.
The estimator recovers its plane from depth and registers its asymmetric outline.
It never accesses the physics state or a previous or future frame.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from visual_lab.vision import _camera, _colours
from .geometry import CELLS, CELL, HEIGHT, FLOOR

_DIRS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
_ANGLES = np.deg2rad(np.arange(-180., 180., 3.))


def _segments(cells):
    """Cell edges exposed on the contour, without internal seams."""
    free = cells[:, None, :]+CELL*_DIRS
    keep = np.linalg.norm(free[:, :, None]-cells, axis=-1).min(2) > .5*CELL
    i, j = np.where(keep)
    return cells[i]+.5*CELL*_DIRS[j], _DIRS[j]


_TEMPLATES = tuple(_segments(np.asarray(cells, float)) for cells in CELLS)


def _match(edge, center, template, pitch):
    """Search the entire circle, then fit edge normals to sub-pixel precision."""
    origin, normal = template
    ox, oy = origin.T
    vertical = normal[:, 0] != 0

    def distances(u, v):
        # Squared distance to a finite horizontal or vertical line segment.
        a, b = abs(u[..., None]-ox), abs(v[..., None]-oy)
        return (np.where(vertical, a, b)**2
                + np.maximum(0., np.where(vertical, b, a)-.5*CELL)**2)

    x, y = (edge[::max(1, len(edge)//80)]-center).T
    c, s = np.cos(_ANGLES)[:, None], np.sin(_ANGLES)[:, None]
    d2 = distances(c*x+s*y, c*y-s*x)
    best = np.minimum(d2.min(-1), (.35*CELL)**2).mean(-1).argmin()
    yaw = _ANGLES[best]
    for scale in (3., 2., 1., 1., 1.):
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        u, v = ((edge-center)@R).T
        d2 = distances(u, v)
        idx = d2.argmin(1)
        nx, ny = normal[idx].T
        residual = (u-ox[idx])*nx + (v-oy[idx])*ny
        jac = np.column_stack((nx, ny, u*ny-v*nx))
        weighted = jac.T/(1+d2.min(1)/(scale*pitch)**2)
        step = np.linalg.solve(weighted@jac, weighted@residual)
        center = center+R@step[:2]
        yaw += step[2]
    if (d2.min(1) < (1.45*pitch)**2).mean() < .70:
        return None
    return center, yaw


def _top(points, pixel_indices):
    """Fit the upward-facing plane, ignoring side faces and remote paint noise."""
    # Initialize from local surface normals, so a tilted face need not fit
    # within a narrow horizontal depth band.
    rows, cols = pixel_indices
    lookup = np.full((rows.max()+2, cols.max()+2), -1)
    lookup[rows, cols] = np.arange(len(points))
    right, down = lookup[rows, cols+1], lookup[rows+1, cols]
    local = np.cross(points[down]-points, points[right]-points)
    length = np.linalg.norm(local, axis=1)
    mask = (right >= 0) & (down >= 0) & (local[:, 2] > .8*length)
    for cutoff in (.002, .001, .00065, .00065):
        p = points[mask]
        if len(p) < 32:
            return None
        center = p.mean(0)
        _, axes = np.linalg.eigh((p-center).T@(p-center))
        normal = axes[:, 0]
        if normal[2] < 0:
            normal *= -1
        offset = np.median(p@normal)
        mask = abs(points@normal-offset) < cutoff
    if normal[2] < .8 or mask.sum() < 32:
        return None
    return normal, offset, mask


def _register(index, v, u, points, eye, rays):
    fit = _top(points, (v-v.min(), u-u.min()))
    if fit is None:
        return None
    normal, offset, mask = fit
    v, u, points = v[mask], u[mask], points[mask]
    # Depth of the ray-plane intersection and its local image area Jacobian.
    distance = eye@normal-offset
    plane_rays = np.column_stack((u, v, np.ones(len(u))))@rays.T
    incidence = abs(plane_rays@normal)
    areas = abs(np.linalg.det(rays))*distance**2 / np.maximum(incidence, 1.e-9)**3
    coverage = areas.sum()/(len(CELLS[index])*CELL**2)
    # A missing arm of the silhouette can create a spurious 180-degree match.
    if not .80 < coverage < 1.20:
        return None
    center = np.average(points, axis=0, weights=areas)
    center += (offset-center@normal)*normal
    # Use the midpoint of each binary silhouette transition on the fitted plane.
    local_v, local_u = v-v.min()+1, u-u.min()+1
    image = np.zeros((local_v.max()+2, local_u.max()+2), bool)
    image[local_v, local_u] = True
    du, dv = _DIRS.T
    inside = image[local_v[:, None]+dv, local_u[:, None]+du]
    row, k = np.where(~inside & (inside.sum(1)[:, None] >= 2))
    if len(row) < 24:
        return None
    pixel = np.column_stack((u[row]+.5*du[k], v[row]+.5*dv[k], np.ones(len(row))))
    ray = pixel@rays.T
    border = eye - distance*ray/(ray@normal)[:, None]
    tangent = np.cross([0., 1., 0.], normal)
    tangent /= np.linalg.norm(tangent)
    basis = np.stack((tangent, np.cross(normal, tangent)), axis=1)
    xy = (border-center)@basis
    estimate = _match(xy, np.zeros(2), _TEMPLATES[index], np.sqrt(np.median(areas)))
    if estimate is None:
        return None
    shift, yaw = estimate
    center += basis@shift - .5*HEIGHT*normal
    c, s = np.cos(yaw), np.sin(yaw)
    orientation = np.column_stack((basis@np.array([[c, -s], [s, c]]), normal))
    return np.r_[center, Rotation.from_matrix(orientation).as_quat()]


def estimate(rgb, depth, K, T):
    """World XYZ metres and XYZW quaternion for each object, NaNs on a miss.

    Depth is positive camera-axis distance in metres. T maps camera coordinates
    into world coordinates. Integer indices are pixel centers. The object frame
    is at its uniform-volume centroid. Paint identities follow CELLS order.
    """
    result = np.full((len(CELLS), 7), np.nan)
    if rgb is None or depth is None:
        return result
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if (rgb.ndim != 3 or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8
            or depth.shape != rgb.shape[:2] or depth.dtype.kind not in 'fiu'):
        raise ValueError('Expected aligned uint8 RGB(A) and optical-axis depth')
    eye, rays = _camera(K, T)
    h, w = depth.shape
    dz = rays[2, 2]+rays[2, 0]*np.arange(w)+rays[2, 1]*np.arange(h)[:, None]
    height = eye[2]+depth*dz
    v, u = np.where((depth > 0) & (height > FLOOR+.25*HEIGHT) & (height < FLOOR+4*HEIGHT))
    labels = _colours(rgb[v, u])
    for index in range(len(CELLS)):
        mask = labels == index+1
        if mask.sum() < 32:
            continue
        x, y = u[mask], v[mask]
        ray = np.column_stack((x, y, np.ones(len(x))))@rays.T
        points = eye+ray*depth[y, x, None]
        try:
            row = _register(index, y, x, points, eye, rays)
        except np.linalg.LinAlgError:
            continue
        if row is not None:
            result[index] = row
    return result
