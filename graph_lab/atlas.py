"""RTX replay camera for V14. Render recorded poses without advancing physics."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

from impact_lab.protocol import HZ
from visual_lab.franka import _box, _surface
from visual_lab.spec import COLORS

COLS, ROWS, SIDE = 4, 2, 352
N = COLS*ROWS
WIDTH, HEIGHT = COLS*SIDE, ROWS*SIDE
PITCH, Z = 1., .155
# At the sphere centre plane each 352 px tile spans one metre.
FOCAL = 2.*WIDTH
K = np.array([[FOCAL, 0., (WIDTH-1)/2], [0., FOCAL, (HEIGHT-1)/2], [0., 0., 1.]])
T = np.diag([1., -1., -1., 1.])
T[2, 3] = Z+FOCAL*PITCH/SIDE
CROP = np.array([(j*SIDE, i*SIDE) for i in range(ROWS) for j in range(COLS)])
K_TILES = np.tile(K, (N, 1, 1))
K_TILES[:, :2, 2] -= CROP
CENTER = (CROP + SIDE/2 - np.array([WIDTH, HEIGHT])/2)*[PITCH/SIDE, -PITCH/SIDE]
TICKS = (HZ*np.arange(1, 12)[:, None]-np.array([8, 4, 0])).ravel()
# Reject the static plane using captured depth alone. This cutoff lies below
# the lowest visible sphere silhouette and above the table.
MAX_DEPTH = T[2, 3]-(Z-.035)
MARKER_Z = .110
MARKER_X = np.linspace(-1.6, 1.6, len(TICKS))


def studio(stage):
    floor = _box(stage, 'Table', (0., 0., .08), (5., 3., .04))
    _surface(stage, floor, (.065, .095, .12))
    # A moving red square in the empty strip between rows identifies the
    # requested frame independently of all sphere poses. Its top is below
    # the depth cutoff, so the synchronization target is absent from crops.
    marker = UsdGeom.Cube.Define(stage, '/World/FrameMarker')
    marker.CreateSizeAttr(1.)
    stamp = marker.AddTranslateOp()
    marker.AddScaleOp().Set(Gf.Vec3f(.030, .030, .010))
    _surface(stage, marker, (1., .006, .003))
    bodies, materials = [], []
    for i in range(N):
        for j, color in enumerate(COLORS):
            sphere = UsdGeom.Sphere.Define(stage, f'/World/Body_{i}_{j}')
            if i == 0:
                _surface(stage, sphere, color)
                materials.append(UsdShade.Material.Get(stage, f'/World/Looks/Launch_Body_{i}_{j}'))
            else:
                UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(materials[j])
            bodies.append((sphere.AddTranslateOp(), sphere.CreateRadiusAttr()))
    UsdLux.DomeLight.Define(stage, '/World/Dome').CreateIntensityAttr(680.)
    light = UsdLux.DistantLight.Define(stage, '/World/Key')
    light.CreateIntensityAttr(930.)
    light.AddRotateXYZOp().Set(Gf.Vec3f(-18, 30, 0))
    top = UsdGeom.Camera.Define(stage, '/World/Top')
    top.CreateHorizontalApertureAttr(20.)
    top.CreateVerticalApertureAttr(20.*HEIGHT/WIDTH)
    top.CreateFocalLengthAttr(20.*FOCAL/WIDTH)
    top.CreateClippingRangeAttr((.1, 12.))
    top.AddTranslateOp().Set(Gf.Vec3d(0., 0., float(T[2, 3])))
    return bodies, stamp


def pose(bodies, stamp, k, xy, radii=None):
    points = xy+CENTER[:, None]
    with Sdf.ChangeBlock():
        stamp.Set(Gf.Vec3d(float(MARKER_X[k]), 0., MARKER_Z-.005))
        if radii is not None:
            for (_, radius), value in zip(bodies, radii.ravel()):
                radius.Set(float(value))
        for (translation, _), (x, y) in zip(bodies, points.reshape(-1, 2)):
            translation.Set(Gf.Vec3d(float(x), float(y), Z))


def synchronized(image, depth, k):
    """Check the predicted patch for the marker in both RTX buffers."""
    marker_depth = T[2, 3]-MARKER_Z
    u = round(K[0, 2]+FOCAL*MARKER_X[k]/marker_depth)
    v = round(K[1, 2])
    idx = np.s_[v-2:v+3, u-2:u+3]
    r, g, b = image[idx].astype(float).transpose(2, 0, 1)
    color_ok = (r > 80) & (r > 1.5*g) & (r > 1.5*b)
    depth_ok = abs(depth[idx]-marker_depth) < .003
    return np.count_nonzero(color_ok & depth_ok) >= 20


def tiles(array):
    """Arrange pixel crops in row-major order without resampling."""
    extra = array.shape[2:]
    return array.reshape(ROWS, SIDE, COLS, SIDE, *extra).swapaxes(1, 2).reshape(N, SIDE, SIDE, *extra)


def read(path, ticks):
    with np.load(path, allow_pickle=False) as src:
        attrs = src['attrs'][:N].copy()
        xy = src['state'][:N, ticks, :, :2]
    if (attrs.shape != (N, 4, 3) or xy.shape != (N, len(ticks), 4, 2)
            or not np.isfinite(xy).all() or not np.isfinite(attrs).all()
            or np.max(abs(xy)) > .45 or np.any((attrs[..., 1] < .04) | (attrs[..., 1] > .056))):
        raise ValueError('Expected eight four-sphere V14 worlds at 120 Hz')
    return xy, attrs[:, :, 1]


def render(data, out, splits, smoke, passes):
    ticks = TICKS[:6] if smoke else TICKS
    world = World(stage_units_in_meters=1., device='cpu', backend='numpy')
    bodies, stamp = studio(omni.usd.get_context().get_stage())
    xy, radii = read(data/f'{splits[0]}.npz', ticks)
    pose(bodies, stamp, 0, xy[:, 0], radii)
    world.reset()
    camera = CameraSensor('/World/Top', resolution=(HEIGHT, WIDTH),
                          annotators=['rgb', 'distance_to_image_plane'])
    for _ in range(16):
        world.render()
    report = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                  hz=HZ, renders=passes, smoke=smoke, ticks=ticks.tolist(), worlds=list(range(N)),
                  atlas_wh=[WIDTH, HEIGHT], tile_px=SIDE, pitch_m=PITCH, z_m=Z,
                  calibration='K is full frame. Use K_tiles[i], T, center[i] on crop i.',
                  synchronization='A red depth marker moves to a unique slot per frame in the gap '
                                  'between rows. Require agreement in both buffers before sampling.',
                  depth='RTX distance_to_image_plane in metres. RGB and depth zeroed for '
                        f'invalid depth or depth at least {MAX_DEPTH:.3f} m, excluding the table.',
                  files={})
    for split in splits:
        path = data/f'{split}.npz'
        xy, radii = read(path, ticks)
        rgb = np.empty((N, len(ticks), SIDE, SIDE, 3), np.uint8)
        depth = np.empty(rgb.shape[:-1], np.float32)
        extra_passes = []
        for k, t in enumerate(ticks):
            pose(bodies, stamp, k, xy[:, k], radii if k == 0 else None)
            for _ in range(passes+(2 if k == 0 else 0)):
                world.render()
            for extra in range(25):
                image = camera.get_data('rgb')[0].numpy()[:, :, :3].copy()
                d = camera.get_data('distance_to_image_plane')[0].numpy().reshape(HEIGHT, WIDTH).copy()
                if synchronized(image, d, k):
                    extra_passes.append(extra)
                    break
                world.render()
            else:
                Image.fromarray(image).save(out/f'{split}_marker_failure.png')
                raise RuntimeError(f'No synchronized RGB-D frame at {split}/{t}')
            if k == 0:
                Image.fromarray(image).save(out/f'{split}_preview.png')
            background = ~np.isfinite(d) | (d <= 0) | (d >= MAX_DEPTH)
            d[background] = 0.
            image[background] = 0
            rgb[:, k], depth[:, k] = tiles(image), tiles(d)
            counts = np.count_nonzero(depth[:, k], axis=(1, 2))
            if np.any((counts < 1000) | (counts > 8500)):
                raise RuntimeError(f'Unexpected foreground pixel count at {split}/{t}: {counts}')
            if k % 3 == 2:
                print(f'[RTX] {split} tick {t}, object pixel range {counts.min()}..{counts.max()}', flush=True)
        dest = out/f'{split}_camera.npz'
        with path.open('rb') as file:
            sha = hashlib.file_digest(file, 'sha256').hexdigest()
        np.savez_compressed(dest, rgb=rgb, depth=depth, ticks=ticks, K=K, K_tiles=K_TILES,
                            T=T, center=CENTER, z=Z, palette=COLORS, hz=HZ, crop_xy=CROP,
                            max_depth=MAX_DEPTH, source_sha256=sha)
        with dest.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        report['files'][dest.name] = dict(source=path.name, source_sha256=sha,
                                         sha256=digest, bytes=dest.stat().st_size,
                                         extra_passes=extra_passes)
        print(f'[RTX] {dest.name} {dest.stat().st_size/1.e6:.2f} MB', flush=True)
        del rgb, depth
    (out/'atlas.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n',
                                  encoding='utf8', newline='\n')
