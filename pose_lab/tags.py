"""Single-frame 6D pose estimation with calibrated, dense coordinate fiducials.

The three compound shapes carry a known artificial emissive coating in object
coordinates. RGB labels local surface points and depth locates the same points
in camera coordinates. This is a controlled correspondence experiment.
"""
import numpy as np
from .geometry import CELL, CELLS, FLOOR, HEIGHT

_STRETCH = np.array([9., 9., 6.])
_ORIGIN = np.array([[.50, .50, .15+.325*j] for j in range(len(CELLS))])


def encode(index, xyz):
    """Linear RGB at object-frame surface vertices, in XYZ metres."""
    return np.asarray(xyz, float)*_STRETCH + _ORIGIN[index]


def _inverse(lut):
    """Map quantized sensor codes to linear emissive intensities."""
    codes = np.arange(256)
    if lut is None:
        c = codes/255.
        linear = np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
        return np.repeat(linear[:, None], 3, axis=1)
    lut = np.asarray(lut, float)
    if lut.shape != (65, 3) or not np.isfinite(lut).all():
        raise ValueError('Expected a 65 by 3 RGB calibration table')
    channels = []
    for channel in lut.T:
        observed, ids = np.unique(np.maximum.accumulate(channel), return_inverse=True)
        if len(observed) < 16:
            raise ValueError('Insufficient camera response for dense fiducials')
        source = np.bincount(ids, weights=np.arange(65)/64.)/np.bincount(ids)
        channels.append(np.interp(codes, observed, source))
    return np.stack(channels, axis=1)


def _faces(centers):
    """Outer rectangle centres and half-extents of a union of grid cells."""
    origins, extents = [], []
    half = np.array([CELL, CELL, HEIGHT])*.5
    for x, y in centers:
        for normal in np.vstack((np.eye(3), -np.eye(3))):
            neighbor = [x, y]+CELL*normal[:2]
            if normal[2] == 0 and np.linalg.norm(centers-neighbor, axis=-1).min() < .5*CELL:
                continue
            origins.append([x, y, 0.]+normal*half)
            extents.append(half*(1.-abs(normal)))
    return np.stack(origins), np.stack(extents)


_FACES = tuple(_faces(c) for c in CELLS)


def _surface(index, xyz):
    """Use the known geometry to snap quantized colors to the nearest exposed face."""
    centers, extents = _FACES[index]
    offset = xyz[:, None]-centers
    residual = offset-np.clip(offset, -extents, extents)
    error = np.einsum('nki,nki->nk', residual, residual)
    closest = residual[np.arange(len(xyz)), error.argmin(1)]
    return xyz-closest, (error.min(1) < .003**2)


def _register(local, measured):
    """Robust weighted orthogonal Procrustes. A single visible plane can suffice."""
    from scipy.spatial.transform import Rotation

    if len(local) < 28:
        return None
    # RGB contamination near silhouettes can assign faraway pixels to this body.
    keep = np.linalg.norm(measured-np.median(measured, axis=0), axis=1) < .125
    local, measured = local[keep], measured[keep]
    if len(local) < 28:
        return None
    w = np.ones(len(local))
    for sigma in (.007, .003, .0015, .001, .001):
        w /= w.sum()
        a, b = w@local, w@measured
        left, _, right = np.linalg.svd(((local-a)*w[:, None]).T@(measured-b))
        R = right.T @ left.T
        if np.linalg.det(R) < 0:
            right[-1] *= -1
            R = right.T @ left.T
        center = b-R@a
        err = np.linalg.norm(local@R.T+center-measured, axis=-1)
        w = 1/(1+(err/sigma)**2)
    good = err < .003
    if good.sum() < max(28, len(local)*.55):
        return None
    xy = local[good]-local[good].mean(0)
    # Reject tiny or nearly collinear fragments with an unobservable spin.
    if np.linalg.eigvalsh(xy.T@xy/len(xy))[1] < .003**2:
        return None
    return np.r_[center, Rotation.from_matrix(R).as_quat()]


def estimate(rgb, depth, K, T, center, lut=None):
    """Return local-world XYZ and XYZW for each visible solid, NaNs on a miss.

    Use tile-local intrinsics, optical-axis depth in metres, a camera-to-world
    transform and the XY offset of the tile. The optional 65-patch grayscale
    calibration maps emitted intensity to observed uint8 RGB. This function
    sees a single frame and requires neither a previous pose nor an object mask.
    """
    from visual_lab.vision import _camera

    result = np.full((len(CELLS), 7), np.nan)
    if rgb is None or depth is None:
        return result
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if (rgb.ndim != 3 or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8
            or depth.shape != rgb.shape[:2] or depth.dtype.kind not in 'fiu'):
        raise ValueError('Expected aligned uint8 RGB(A) and optical-axis depth')
    center = np.asarray(center, float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('Expected a finite tile center XY')
    eye, rays = _camera(K, T)
    h, w = depth.shape
    zdir = rays[2, 2]+rays[2, 0]*np.arange(w)+rays[2, 1]*np.arange(h)[:, None]
    z = eye[2]+depth*zdir
    v, u = np.where((depth > 0) & (z > FLOOR+.001) & np.isfinite(z))
    if not len(v):
        return result
    world = eye+(np.column_stack((u, v, np.ones(len(u))))@rays.T)*depth[v, u, None]
    world[:, :2] -= center
    linear = _inverse(lut)[rgb[v, u, :3], np.arange(3)]
    for i, origin in enumerate(_ORIGIN):
        valid = abs(linear[:, 2]-origin[2]) < .117
        if valid.sum() < 28:
            continue
        local, mask = _surface(i, (linear[valid]-origin)/_STRETCH)
        try:
            pose = _register(local[mask], world[valid][mask])
        except np.linalg.LinAlgError:
            continue
        if pose is not None:
            result[i] = pose
    return result
