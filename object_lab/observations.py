"""V17 RGB-D tracking. Shape, position and orientation come from pixels only."""
import hashlib

import numpy as np

from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from visual_lab.spec import COLORS as FOUR_PAINTS
from visual_lab.vision import _camera, _colours as four_colours

COLORS = np.vstack((FOUR_PAINTS, [.012, .145, .98]))


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def schedule(ticks, hz=5):
    """Take only causal samples, ending each burst at its scheduled update."""
    if hz not in (1, 5):
        raise ValueError('Expected a 1 or 5 Hz update rate')
    anchors = np.arange(HZ//hz, ticks, HZ//hz)
    return (anchors[:, None]-[3, 1, 0]).ravel()


def encode(ptr, pixel, color, distance):
    """Lossless modular differences along each raster, resetting at tile starts."""
    starts = ptr[:-1]

    def delta(a):
        out = np.empty_like(a)
        np.subtract(a[1:], a[:-1], out=out[1:])
        out[starts] = a[starts]
        return out

    return dict(ptr=ptr, pixel_delta=delta(pixel), color_delta=delta(color),
                depth_delta=delta(distance.view(np.uint32)))


def decode(z, index):
    """Return sparse pixel numbers, RGB and optical metres for a single tile."""
    a, b = z['ptr'][index:index+2]

    def integrate(name):
        values = z[name][a:b]
        return np.cumsum(values, axis=0, dtype=values.dtype)

    return (integrate('pixel_delta'), integrate('color_delta'),
            integrate('depth_delta').view(np.float32))


def _colours(rgb):
    """A blue identity extends the four saturated display-space paint classes."""
    labels = four_colours(rgb)
    r, g, b = rgb[:, :3].astype(np.float32).T
    labels[(b > 60) & (r < .55*b) & (g < .80*b) & (g > .8*r)] = 5
    return labels


def _clouds(pixel, color, distance, width, K, T, count):
    eye, rays = _camera(K, T)
    y, x = np.divmod(pixel.astype(np.int64), width)
    ray = np.column_stack((x, y, np.ones(len(x))))@rays.T
    points = eye+ray*distance[:, None]
    labels = _colours(color)
    good = np.isfinite(distance) & (distance > 0) & (points[:, 2] > FLOOR+.0005)
    active = pixel[good]
    for i in range(count):
        ids = np.flatnonzero(good & (labels == i+1))
        if len(ids) < 32:
            continue
        # Discard isolated antialiased pixels on remote bodies. The longest
        # possible diameter is the diagonal of a 4 x 4 tile extrusion.
        q = points[ids]
        ids = ids[np.linalg.norm(q-np.median(q, axis=0), axis=1) < .16]
        if len(ids) >= 32:
            yield i, y[ids], x[ids], points[ids], eye, rays, active, width


def _dense(rgb, depth, K, T, count):
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if (count not in (3, 5) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[-1] not in (3, 4) or depth.shape != rgb.shape[:2]):
        raise ValueError('Expected aligned RGB-D and three or five pieces')
    ids = np.flatnonzero(np.isfinite(depth) & (depth > 0))
    return _clouds(ids, rgb.reshape(-1, rgb.shape[2])[ids], depth.ravel()[ids],
                   depth.shape[1], K, T, count)


def scan(rgb, depth, K, T, count=5):
    """Infer occupancy from the top-plane area of an upright canonical scan."""
    shapes = [None]*count
    for i, v, u, xyz, eye, rays, _, _ in _dense(rgb, depth, K, T, count):
        face = abs(xyz[:, 2]-FLOOR-HEIGHT) < .002
        if face.sum() < 32:
            continue
        xy = xyz[face, :2]
        grid = np.floor((xy-np.quantile(xy, .01, axis=0))/CELL).astype(int)
        idx, key = np.unique(grid, axis=0, return_inverse=True)
        dz = np.column_stack((u[face], v[face], np.ones(len(xy))))@rays[2]
        area = abs(np.linalg.det(rays))*(eye[2]-FLOOR-HEIGHT)**2/abs(dz)**3
        coverage = np.bincount(key.ravel(), weights=area)/CELL**2
        occupied = idx[coverage > .5]
        if 5 <= len(occupied) <= 7 and abs(coverage.sum()-len(occupied)) < .48:
            shapes[i] = (occupied-occupied.mean(0))*CELL
    lost = [i for i, c in enumerate(shapes) if c is None]
    if lost:
        raise ValueError(f'Incomplete canonical scan for object indices {lost}')
    return tuple(shapes)


def _disambiguate(row, cells, v, u, points, eye, rays, active, width):
    """Check a partial view against empty pixels near the measured silhouette."""
    from scipy.spatial.transform import Rotation
    from unified_lab.vision import _PERMUTATIONS, _depth_errors

    tiles = np.column_stack((cells, np.zeros(len(cells))))
    half = .5*np.array([CELL, CELL, HEIGHT])
    # Keep nearby rays only where no body was measured. Another paint may
    # hide part of this object and therefore supplies no negative evidence.
    steps = np.array([-9, -3, 3, 9])
    ids = (v*width+u)[::6, None]+np.r_[steps, width*steps]
    free = np.setdiff1d(ids, active)
    y, x = np.divmod(free[::max(1, len(free)//128)], width)
    bg = np.column_stack((x, y, np.ones(len(x))))@rays.T
    fg = points[np.linspace(0, len(points)-1, min(224, len(points)), dtype=int)]-eye

    def score(centers, bases):
        origins = np.einsum('bi,bij->bj', eye-centers, bases)
        positive = _depth_errors(tiles, origins, fg@bases)
        loss = np.minimum(positive, .012).mean(1)
        if len(bg):
            loss += .016*np.isfinite(_depth_errors(tiles, origins, bg@bases)).mean(1)
        z = bases[:, 2]
        floor = centers[:, 2]+(z@tiles.T).min(1)-abs(z)@half
        return loss+np.maximum(FLOOR-floor-.0015, 0.)

    base = Rotation.from_quat(row[3:]).as_matrix()
    original = score(row[None, :3], base[None])[0]
    if original < .001:
        return row
    anchor = np.median(points, axis=0)
    p = points-anchor
    axes = [base]
    # An edge-standing extrusion looks rectangular. Recover the two in-plane
    # axes even when grazing-angle side normals are mixed with depth steps.
    face = abs((eye-anchor)@base).argmax()
    if face != 2:
        a, b, n = np.roll(base, 2-face, axis=1).T
        t = np.deg2rad(np.arange(0., 180., .5))
        directions = np.cos(t)[:, None]*a+np.sin(t)[:, None]*b
        spans = np.ptp(p[::3]@directions.T, axis=0)
        axis = directions[(spans[:180]*spans[180:]).argmin()]
        axes.append(np.column_stack((axis, np.cross(n, axis), n)))
    best = original
    low, high = tiles.min(0)-half, tiles.max(0)+half
    for frame in axes:
        q = p@frame
        lo, hi = np.quantile(q, [.005, .995], axis=0)
        for side, quantile in ((lo, .04), (hi, .96)):
            edge = np.quantile(q, quantile, axis=0)
            for j in range(3):
                support = q[abs(q[:, j]-edge[j]) < .0002, j]
                if len(support) > .045*len(q):
                    side[j] = np.median(support)
        a, b = lo@_PERMUTATIONS, hi@_PERMUTATIONS
        left, right = np.minimum(a, b)-low, np.maximum(a, b)-high
        # Occlusion can remove either extreme of a body-frame axis.
        use = (right-left < .007).all(1)
        if not use.any():
            continue
        bases = (frame@_PERMUTATIONS)[use]
        left, right = left[use], right[use]
        options = np.indices((2, 2, 2)).reshape(3, -1).T
        shifts = np.where(options[:, None], left, right)
        centers = anchor+np.einsum('bij,abj->abi', bases, shifts)
        centers = centers.reshape(-1, 3)
        bases = np.tile(bases, (len(options), 1, 1))
        loss = score(centers, bases)
        i = loss.argmin()
        if loss[i]+.00015 < best:
            best = loss[i]
            row = np.r_[centers[i], Rotation.from_matrix(bases[i]).as_quat()]
    return row


def _register(clouds, layout):
    from unified_lab.vision import _solid, _upright

    poses = np.full((len(layout), 7), np.nan)
    for i, *cloud, active, width in clouds:
        try:
            row = _upright(layout[i], *cloud, tabletop=False)
            if row is None:
                row = _solid(layout[i], *cloud)
                if row is not None:
                    row = _disambiguate(row, layout[i], *cloud, active, width)
        except np.linalg.LinAlgError:
            continue
        if row is not None:
            poses[i] = row
    return poses


def estimate(rgb, depth, K, T, layout):
    """Single-frame XYZ and XYZW, one row per paint. Lost rows are NaN."""
    return _register(_dense(rgb, depth, K, T, len(layout)), layout)


def burst_states(raw):
    """V16 twist gates. Never fill a miss with information from a later burst."""
    from unified_lab.observations import twist

    worlds, t, count, dim = raw.shape
    if t % 3 or dim != 7 or count not in (3, 5):
        raise ValueError('Expected triplets of XYZ and XYZW per body')
    out = np.full((worlds, t//3, count, 13), np.nan)
    for i in range(worlds):
        for j, triplet in enumerate(raw[i].reshape(-1, 3, count, 7)):
            state = twist(triplet)
            if state is not None:
                out[i, j] = state
    return out


def _calibration(z):
    """Check tile crops, principal points and optical-axis extrinsics together."""
    depth, rgb = z['scan_depth'], z['scan_rgb']
    if depth.ndim != 2 or rgb.shape != (*depth.shape, 3):
        raise ValueError('Invalid scan dimensions')
    K, T, crop = z['K'], z['T'], z['crop_xy']
    _camera(K, T)
    if (crop.shape != (8, 2) or z['K_tiles'].shape != (8, 3, 3)
            or z['center'].shape != (8, 2) or not np.allclose(T[:3, :3], np.diag([1, -1, -1]))):
        raise ValueError('Expected eight calibrated overhead tiles')
    tiles = np.tile(K, (8, 1, 1))
    tiles[:, :2, 2] -= crop
    px = crop+(np.array(depth.shape[::-1])-1)/2-K[:2, 2]
    center = px*[1., -1.]*(T[2, 3]-z['z'])/K.diagonal()[:2]
    if not np.allclose(tiles, z['K_tiles']) or not np.allclose(center, z['center']):
        raise ValueError('Inconsistent atlas calibration')
    poses = np.tile(T, (8, 1, 1))
    poses[:, :2, 3] -= z['center']
    return tiles, poses


def observe(source, source_sha, ticks):
    """Read a sparse archive and recover layout, pixel ticks, poses and twists."""
    with np.load(source, allow_pickle=False) as archive:
        z = dict(archive)
    count = int(z['count'])
    if (str(z['source_sha256']) != source_sha or int(z['hz']) != HZ
            or count not in (3, 5)):
        raise ValueError('Mismatched camera provenance')
    scheduled = schedule(ticks, int(z['burst_hz']))
    if not len(scheduled) or not np.array_equal(z['ticks'], scheduled):
        raise ValueError('Camera ticks do not match the prescribed causal bursts')
    ptr = z['ptr']
    if (ptr.shape != (8*len(scheduled)+1,) or ptr.dtype.kind != 'i'
            or ptr[0] != 0 or (np.diff(ptr) <= 0).any()
            or z['color_delta'].shape != (ptr[-1], 3) or z['color_delta'].dtype != np.uint8
            or any(z[k].shape != (ptr[-1],) or z[k].dtype != np.uint32
                   for k in ('pixel_delta', 'depth_delta'))):
        raise ValueError('Invalid sparse pixel offsets or payload')
    K, T = _calibration(z)
    layout = scan(z['scan_rgb'], z['scan_depth'], K[0], T[0], count)
    poses = np.empty((8, len(scheduled), count, 7))
    image = z['scan_depth']
    for k in range(len(scheduled)):
        for i in range(8):
            ids, rgb, d = decode(z, 8*k+i)
            if (ids[-1] >= image.size or np.any(ids[1:] <= ids[:-1])
                    or not np.isfinite(d).all() or (d <= 0).any()):
                raise ValueError('Invalid raster order or optical depth')
            clouds = _clouds(ids, rgb, d, image.shape[1], K[i], T[i], count)
            poses[i, k] = _register(clouds, layout)
    return layout, scheduled, poses, burst_states(poses)
