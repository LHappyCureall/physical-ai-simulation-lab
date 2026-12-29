"""Markerless single-frame registration from one canonical RGB-D shape scan.

Inputs are aligned pinhole RGB and optical-axis depth in metres. K uses integer
pixel centres and T takes right/down/forward camera coordinates into world.
Only the paint order, pitch, height and floor are known before scanning.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from visual_lab.vision import _camera, _colours
from pose_lab.geometry import CELL, HEIGHT, FLOOR
from pose_lab.camera import _top, _match, _segments, _DIRS


def _clouds(rgb, depth, K, T):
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
    v, u = np.where((depth > 0) & (height > FLOOR+.0005) & np.isfinite(depth))
    labels = _colours(rgb[v, u])
    for index in range(3):
        mask = labels == index+1
        if mask.sum() < 32:
            continue
        x, y = u[mask], v[mask]
        ray = np.column_stack((x, y, np.ones(len(x))))@rays.T
        points = eye+ray*depth[y, x, None]
        yield index, y, x, points, eye, rays


def scan(rgb, depth, K, T):
    """Infer three centred tile sets in yellow, red, green order, in metres.

    Require an isolated, upright, yaw-zero view of the complete top faces.
    Each grid is anchored by its own measured lower left corner. Area votes
    reject side faces, isolated paint noise and subpixel grid spillover.
    """
    shapes = [None]*3
    for i, v, u, xyz, eye, rays in _clouds(rgb, depth, K, T):
        face = abs(xyz[:, 2]-FLOOR-HEIGHT) < .002
        if face.sum() < 32:
            continue
        xy = xyz[face, :2]
        anchor = np.quantile(xy, .01, axis=0)
        grid = np.floor((xy-anchor)/CELL).astype(int)
        idx, key = np.unique(grid, axis=0, return_inverse=True)
        dz = np.column_stack((u[face], v[face], np.ones(len(xy))))@rays[2]
        area = abs(np.linalg.det(rays))*(eye[2]-FLOOR-HEIGHT)**2 / abs(dz)**3
        coverage = np.bincount(key.ravel(), weights=area) / CELL**2
        occupied = idx[coverage > .5]
        if 5 <= len(occupied) <= 7 and abs(coverage.sum()-len(occupied)) < .48:
            shapes[i] = (occupied-occupied.mean(0))*CELL
    if any(c is None for c in shapes):
        raise ValueError('Incomplete RGB-D scan of the three upright pieces')
    return tuple(shapes)


def _upright(cells, v, u, points, eye, rays, tabletop):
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
    coverage = areas.sum()/(len(cells)*CELL**2)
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
    pitch = np.sqrt(np.median(areas))
    best, pose = np.inf, None
    # A visible bottom face reverses chirality. Its outward normal is -R[:,2].
    for sign in ((1,) if tabletop else (1, -1)):
        template = _segments(cells*[1, sign])
        solution = _match(xy, np.zeros(2), template, pitch)
        if solution is None:
            continue
        shift, yaw = solution
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        origin, normals = template
        gap = (xy-shift)@R
        gap = np.maximum(abs(gap[:, None]-origin)-.5*CELL*(1-abs(normals)), 0.)
        error = np.minimum((gap**2).sum(-1).min(1), (.3*CELL)**2).mean()
        if error < best:
            best = error
            pos = center+basis@shift-.5*HEIGHT*normal
            rot = np.column_stack((basis@R*[1, sign], sign*normal))
            pose = np.r_[pos, Rotation.from_matrix(rot).as_quat()]
            if best < (.6*pitch)**2:
                break
    return pose


_PERMUTATIONS = Rotation.create_group('O').as_matrix()
_HALF = np.array([CELL, CELL, HEIGHT])*.5


def _axes(v, u, p, pitch):
    """Obtain an unlabelled orthogonal frame from visible planar patches."""
    y, x = v-v.min(), u-u.min()
    ids = np.full((y.max()+2, x.max()+2), -1)
    ids[y, x] = np.arange(len(p))
    right, down = ids[y, x+1], ids[y+1, x]
    h, w = p[down]-p, p[right]-p
    cross = np.cross(h, w)
    size = np.linalg.norm(cross, axis=1)
    keep = ((right >= 0) & (down >= 0) & (size > 1e-12)
            & (np.maximum(abs(h), abs(w)).max(1) < 24*pitch))
    normals = cross[keep]/size[keep, None]

    def dominant(ns):
        if len(ns) < 12:
            return None
        keys = np.rint(ns*8).astype(int)@[1, 17, 289]
        bins, n = np.unique(keys, return_counts=True)
        a = np.median(ns[keys == bins[n.argmax()]], axis=0)
        a /= np.linalg.norm(a)
        inliers = ns[ns@a > .998]
        if len(inliers) < 10:
            return None
        a = np.median(inliers, axis=0)
        return a/np.linalg.norm(a)

    z = dominant(normals)
    if z is None:
        return None
    x = dominant(normals[abs(normals@z) < .10])
    if x is None:
        # Near a side-on rest, only parallel faces may be observed. The
        # footprint of an edge-standing extrusion is then nearly rectangular.
        a = np.cross(z, np.eye(3)[abs(z).argmin()])
        a /= np.linalg.norm(a)
        b = np.cross(z, a)
        angles = np.deg2rad(np.arange(0., 180., .5))
        axes = a[:, None]*np.cos(angles)+b[:, None]*np.sin(angles)
        spans = np.ptp(p@axes, axis=0)
        x = axes[:, (spans[:180]*spans[180:]).argmin()]
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, z), y, z))


def _depth_errors(cells, origin, directions):
    """First visible hit of each ray against the scanned union of prisms.

    Parameter one on every ray is its measured depth. Scoring the first
    surface penalises models that hide the observed face behind another tile.
    """
    near, far = -np.inf, np.inf
    for k in range(3):
        d = directions[:, :, k, None]
        inv = 1./np.where(abs(d) < 1e-12, 1e-12, d)
        mid = (cells[:, k]-origin[:, k, None, None])*inv
        radius = _HALF[k]*abs(inv)
        near = np.maximum(near, mid-radius)
        far = np.minimum(far, mid+radius)
    hit = np.where(near <= far, near, np.inf).min(2)
    return abs(hit-1.)*np.linalg.norm(directions, axis=2)


def _solid(cells, v, u, points, eye, rays):
    """Globally assign the three surface axes and signs by rendered depth."""
    anchor = np.median(points, axis=0)
    pitch = np.linalg.norm(eye-anchor)*np.linalg.norm(rays[:, 0])
    p = points-anchor
    frame = _axes(v, u, p, pitch)
    if frame is None:
        return None
    tiles = np.column_stack((cells, np.zeros(len(cells))))
    low, high = tiles.min(0)-_HALF, tiles.max(0)+_HALF
    bases = frame@_PERMUTATIONS
    local_eye = (eye-anchor)@bases
    # A support plane facing the camera constrains the centre even if the
    # opposite side is invisible. For tangential axes use both extrema.
    q = p@frame
    # Antialiased paint from another body can straddle a depth discontinuity.
    inner_lo, inner_hi = np.quantile(q, [.08, .92], axis=0)
    keep = ((q >= inner_lo-CELL) & (q <= inner_hi+CELL)).all(1)
    q = q[keep]
    lo, hi = np.quantile(q, [.002, .998], axis=0)
    a, b = lo@_PERMUTATIONS, hi@_PERMUTATIONS
    left, right = np.minimum(a, b)-low, np.maximum(a, b)-high
    shift = np.where(local_eye > 0., right, left)
    shift = np.where(abs(left-right) < 1.7*pitch, (left+right)*.5, shift)
    # Noisy silhouettes are less reliable than repeated coplanar depth
    # measurements. Snap near-support estimates to a consensus plane.
    for j in range(3):
        for sign in (-1, 1):
            coord = sign*q[:, j]
            qmax = np.quantile(coord, .965)
            face = coord[abs(coord-qmax) < .18*pitch]
            if len(face) > max(12, .025*len(p)):
                use = (_PERMUTATIONS[:, j] == sign) & (local_eye > 0.)
                shift = np.where(use, np.median(face)-high, shift)
                use = (_PERMUTATIONS[:, j] == -sign) & (local_eye < 0.)
                shift = np.where(use, -np.median(face)-low, shift)
    subset = points[np.linspace(0, len(p)-1, min(224, len(p)), dtype=int)]
    errors = _depth_errors(tiles, local_eye-shift, (subset-eye)@bases)
    loss = np.minimum(errors, .012).mean(1)
    # A visually plausible fit cannot pass through the support plane.
    z_axis = bases[:, 2]
    z_min = (anchor[2]+(shift*z_axis).sum(1)+(z_axis@tiles.T).min(1)
             - abs(z_axis)@_HALF)
    loss += np.maximum(FLOOR-z_min-.0015, 0.)
    best = loss.argmin()
    if (errors[best] < .0035).mean() < .65:
        return None
    center = anchor+bases[best]@shift[best]
    return np.r_[center, Rotation.from_matrix(bases[best]).as_quat()]


def estimate(rgb, depth, K, T, cells, tabletop=False):
    """Estimate world XYZ and XYZW of each scanned piece. Misses are NaN.

    tabletop=True restricts the solver to the original top face for pushing.
    """
    result = np.full((3, 7), np.nan)
    if rgb is None or depth is None:
        return result
    for i, v, u, xyz, eye, rays in _clouds(rgb, depth, K, T):
        try:
            row = _upright(np.asarray(cells[i]), v, u, xyz, eye, rays, tabletop)
            if row is None and not tabletop:
                row = _solid(np.asarray(cells[i]), v, u, xyz, eye, rays)
        except np.linalg.LinAlgError:
            continue
        if row is not None:
            result[i] = row
    return result
