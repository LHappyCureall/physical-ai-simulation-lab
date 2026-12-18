"""Render recorded compound poses with calibrated surface tags and synchronized RTX RGB-D."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .geometry import CELL, CELLS, FLOOR, HEIGHT as BODY_HEIGHT, HZ
from .tags import encode


COLS, ROWS, SIDE = 4, 2, 448
N = COLS*ROWS
WIDTH, HEIGHT = COLS*SIDE, ROWS*SIDE
PITCH, Z = 1., .15
FOCAL = 2.*WIDTH
K = np.array([[FOCAL, 0., (WIDTH-1)/2], [0., FOCAL, (HEIGHT-1)/2], [0., 0., 1.]])
T = np.diag([1., -1., -1., 1.])
T[2, 3] = Z+FOCAL*PITCH/SIDE
CROP = np.array([(j*SIDE, i*SIDE) for i in range(ROWS) for j in range(COLS)])
K_TILES = np.tile(K, (N, 1, 1))
K_TILES[:, :2, 2] -= CROP
CENTER = (CROP+SIDE/2-np.array([WIDTH, HEIGHT])/2)*[PITCH/SIDE, -PITCH/SIDE]
MARKER_Z, CAL_Z = FLOOR+.003, FLOOR+.0005
MAX_DEPTH = T[2, 3]-(FLOOR+.0045)
CAL_X, CAL_Y = .045*(np.arange(65)-32), .94


def _material(stage, name, emission=None):
    mat = UsdShade.Material.Define(stage, '/World/'+name)
    surface = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Surface'))
    surface.CreateIdAttr('UsdPreviewSurface')
    types = Sdf.ValueTypeNames
    surface.CreateInput('diffuseColor', types.Color3f).Set(Gf.Vec3f(0.))
    surface.CreateInput('useSpecularWorkflow', types.Int).Set(1)
    surface.CreateInput('specularColor', types.Color3f).Set(Gf.Vec3f(0.))
    surface.CreateInput('roughness', types.Float).Set(1.)
    light = surface.CreateInput('emissiveColor', types.Color3f)
    if emission is None:
        reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('ReadColor'))
        reader.CreateIdAttr('UsdPrimvarReader_float3')
        reader.CreateInput('varname', types.String).Set('displayColor')
        reader.CreateOutput('result', types.Float3)
        light.ConnectToSource(reader.ConnectableAPI(), 'result')
    else:
        light.Set(Gf.Vec3f(*emission))
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    return mat


def _painted(stage, name, mat, quads, colors):
    mesh = UsdGeom.Mesh.Define(stage, name)
    points = np.asarray(quads, 'f').reshape(-1, 3)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr([4]*len(quads))
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
        Vt.Vec3fArray.FromNumpy(np.asarray(colors, 'f').reshape(-1, 3)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def _faces(index):
    # Axis-aligned compound boxes in their shared local centroid frame.
    # Build only the exposed faces so adjacent tiles have no coincident planes.
    half = np.array([CELL, CELL, BODY_HEIGHT])*.5
    faces = []
    for xy in CELLS[index]:
        for axis in range(3):
            for sign in (-1, 1):
                direction = np.eye(3)[axis]*sign
                if axis < 2 and np.any(np.linalg.norm(CELLS[index]-xy-CELL*direction[:2], axis=1) < 1.e-7):
                    continue
                u = np.eye(3)[(axis+1) % 3]
                v = np.cross(direction, u)
                faces.append(np.r_[xy, 0.]+half*(direction+np.array([-u-v, u-v, u+v, -u+v])))
    return np.asarray(faces)


def studio(stage):
    floor = UsdGeom.Cube.Define(stage, '/World/Floor')
    floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0., 0., FLOOR-.025))
    floor.AddScaleOp().Set(Gf.Vec3f(5., 3., .05))
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(_material(stage, 'Dark', (.007, .01, .014)))
    marker = UsdGeom.Cube.Define(stage, '/World/FrameMarker')
    marker.CreateSizeAttr(1.)
    stamp = marker.AddTranslateOp()
    marker.AddScaleOp().Set(Gf.Vec3f(.030, .030, .002))
    UsdShade.MaterialBindingAPI.Apply(marker.GetPrim()).Bind(_material(stage, 'Red', (.95, .005, .002)))
    mat = _material(stage, 'LocalCoordinates')
    # Fixed grayscale strip outside every arena. Its 65 patches sample the
    # rendering transfer function independently of the recorded object state.
    square = .015*np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    quads = [square+[x, CAL_Y, CAL_Z] for x in CAL_X]
    gray = np.linspace(0., 1., len(CAL_X))[:, None, None]*np.ones((1, 4, 3))
    _painted(stage, '/World/Calibration', mat, quads, gray)
    pieces = []
    for i in range(N):
        for j in range(3):
            faces = _faces(j)
            mesh = _painted(stage, f'/World/Piece_{i}_{j}', mat, faces, encode(j, faces))
            pieces.append((mesh.AddTranslateOp(), mesh.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)))
    camera = UsdGeom.Camera.Define(stage, '/World/Top')
    camera.CreateHorizontalApertureAttr(20.)
    camera.CreateVerticalApertureAttr(20.*HEIGHT/WIDTH)
    camera.CreateFocalLengthAttr(20.*FOCAL/WIDTH)
    camera.CreateClippingRangeAttr((.1, 12.))
    camera.AddTranslateOp().Set(Gf.Vec3d(0., 0., float(T[2, 3])))
    return pieces, stamp


def pose(pieces, stamp, marker_x, states):
    positions = states[..., :3].copy()
    positions[..., :2] += CENTER[:, None, :]
    with Sdf.ChangeBlock():
        stamp.Set(Gf.Vec3d(float(marker_x), 0., MARKER_Z-.001))
        for (move, turn), p, q in zip(pieces, positions.reshape(-1, 3), states[..., 3:7].reshape(-1, 4)):
            move.Set(Gf.Vec3d(*map(float, p)))
            turn.Set(Gf.Quatd(float(q[3]), Gf.Vec3d(*map(float, q[:3]))))


def synchronized(image, depth, marker_x):
    distance = T[2, 3]-MARKER_Z
    u = round(K[0, 2]+FOCAL*marker_x/distance)
    v = round(K[1, 2])
    idx = np.s_[v-2:v+3, u-2:u+3]
    r, g, b = image[idx].astype(float).transpose(2, 0, 1)
    red = (r > 80) & (r > 1.5*g) & (r > 1.5*b)
    return np.count_nonzero(red & (abs(depth[idx]-distance) < .001)) >= 20


def calibration(image):
    d = T[2, 3]-CAL_Z
    u = np.rint(K[0, 2]+FOCAL*CAL_X/d).astype(int)
    v = round(K[1, 2]-FOCAL*CAL_Y/d)
    return np.array([np.median(image[v-2:v+3, x-2:x+3], axis=(0, 1)) for x in u], np.uint8)


def tiles(array):
    extra = array.shape[2:]
    return array.reshape(ROWS, SIDE, COLS, SIDE, *extra).swapaxes(1, 2).reshape(N, SIDE, SIDE, *extra)


def read(path, ticks):
    with np.load(path, allow_pickle=False) as src:
        states = src['state'][:N, ticks, :, :7]
    if (states.shape != (N, len(ticks), 3, 7) or not np.isfinite(states).all()
            or np.max(abs(states[..., :2])) > .40):
        raise ValueError('Expected eight V15 arenas with three compound pieces')
    np.testing.assert_allclose(np.linalg.norm(states[..., 3:7], axis=-1), 1., atol=1e-4)
    return states


def render(data, out, splits, smoke, passes):
    seconds = 24 if splits[0] == 'endurance' else 6
    ticks = (HZ*np.arange(1, seconds)[:, None]-np.array([2, 1, 0])).ravel()
    markers = np.linspace(-1.6, 1.6, len(ticks))
    if smoke:
        ticks = ticks[:6]
    world = World(stage_units_in_meters=1., device='cpu', backend='numpy')
    pieces, stamp = studio(omni.usd.get_context().get_stage())
    pose(pieces, stamp, markers[0], read(data/f'{splits[0]}.npz', ticks)[:, 0])
    world.reset()
    camera = CameraSensor('/World/Top', resolution=(HEIGHT, WIDTH),
                          annotators=['rgb', 'distance_to_image_plane'])
    for _ in range(16):
        world.render()
    meta = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                hz=HZ, renders=passes, smoke=smoke, ticks=ticks.tolist(), worlds=list(range(N)),
                atlas_wh=[WIDTH, HEIGHT], tile_px=SIDE, pitch_m=PITCH, z_m=Z,
                calibration='K_tiles and center per camera crop. lut[k,i,c] samples gray i/64 at frame k.',
                tags='Visible surface colors encode object-local XYZ and object ID in pose_lab.tags.encode.',
                synchronization='Unique red marker in both RGB and depth checked per frame.',
                depth='Optical-axis metres. Pixels with invalid depth or depth at least '
                      f'{MAX_DEPTH:.4f} m are zeroed in both channels, excluding table and calibration.',
                files={})
    for split in splits:
        path = data/f'{split}.npz'
        states = read(path, ticks)
        rgb = np.empty((N, len(ticks), SIDE, SIDE, 3), np.uint8)
        depth = np.empty(rgb.shape[:-1], np.float32)
        lut = np.empty((len(ticks), len(CAL_X), 3), np.uint8)
        extras = []
        for k, t in enumerate(ticks):
            pose(pieces, stamp, markers[k], states[:, k])
            for _ in range(passes+(2 if k == 0 else 0)):
                world.render()
            for extra in range(25):
                image = camera.get_data('rgb')[0].numpy()[:, :, :3].copy()
                d = camera.get_data('distance_to_image_plane')[0].numpy().reshape(HEIGHT, WIDTH).copy()
                if synchronized(image, d, markers[k]):
                    extras.append(extra)
                    break
                world.render()
            else:
                Image.fromarray(image).save(out/f'{split}_marker_failure.png')
                raise RuntimeError(f'No synchronized RGB-D frame at {split}/{t}')
            lut[k] = calibration(image)
            if k == 0:
                Image.fromarray(image).save(out/f'{split}_preview.png')
                print('[RTX] LUT', lut[k, ::8].tolist(), flush=True)
            background = ~np.isfinite(d) | (d <= 0) | (d >= MAX_DEPTH)
            d[background] = 0.
            image[background] = 0
            rgb[:, k], depth[:, k] = tiles(image), tiles(d)
            counts = np.count_nonzero(depth[:, k], axis=(1, 2))
            if np.any((counts < 250) | (counts > 5500)):
                raise RuntimeError(f'Unexpected foreground pixel count at {split}/{t}: {counts}')
            if k % 3 == 2:
                print(f'[RTX] {split} tick {t}, object pixel range {counts.min()}..{counts.max()}', flush=True)
        dest = out/f'{split}_camera.npz'
        with path.open('rb') as file:
            sha = hashlib.file_digest(file, 'sha256').hexdigest()
        np.savez_compressed(dest, rgb=rgb, depth=depth, ticks=ticks, K=K, K_tiles=K_TILES,
                            T=T, center=CENTER, z=Z, hz=HZ, crop_xy=CROP, lut=lut,
                            max_depth=MAX_DEPTH, source_sha256=sha)
        with dest.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        meta['files'][dest.name] = dict(source=path.name, source_sha256=sha,
                                        sha256=digest, bytes=dest.stat().st_size, extra_passes=extras)
        print(f'[RTX] {dest.name} {dest.stat().st_size/1.e6:.2f} MB', flush=True)
        del rgb, depth
    (out/'atlas.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n',
                                  encoding='utf8', newline='\n')
