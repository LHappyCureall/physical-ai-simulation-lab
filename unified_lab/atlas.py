"""Render unmarked, uniformly painted solids on a neutral table using synchronized RTX RGB-D."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from pose_lab.geometry import CELL, COLORS, FLOOR, HEIGHT as BODY_HEIGHT, HZ, _material
from .shapes import cells


COLS, ROWS, SIDE, GAP = 4, 2, 704, 48
N = COLS*ROWS
WIDTH, HEIGHT = COLS*SIDE, ROWS*SIDE+GAP
PITCH, Z = 1., .15
FOCAL = 2.*WIDTH
K = np.array([[FOCAL, 0., (WIDTH-1)/2], [0., FOCAL, (HEIGHT-1)/2], [0., 0., 1.]])
T = np.diag([1., -1., -1., 1.])
T[2, 3] = Z+FOCAL*PITCH/SIDE
CROP = np.array([(j*SIDE, i*(SIDE+GAP)) for i in range(ROWS) for j in range(COLS)])
K_TILES = np.tile(K, (N, 1, 1))
K_TILES[:, :2, 2] -= CROP
CENTER = (CROP+SIDE/2-np.array([WIDTH, HEIGHT])/2)*[PITCH/SIDE, -PITCH/SIDE]
# The synchronization reference lives in the discarded gap between tile rows.
MARKER_Z = FLOOR+.008
MARKER_X = np.linspace(-1.5, 1.5, 31)
MAX_DEPTH = T[2, 3]-(FLOOR+.0005)


def _faces(layout):
    # Axis-aligned compound boxes in their shared local centroid frame.
    # Build only the exposed faces so adjacent tiles have no coincident planes.
    half = np.array([CELL, CELL, BODY_HEIGHT])*.5
    faces = []
    for xy in layout:
        for axis in range(3):
            for sign in (-1, 1):
                direction = np.eye(3)[axis]*sign
                if axis < 2 and np.any(np.linalg.norm(layout-xy-CELL*direction[:2], axis=1) < 1.e-7):
                    continue
                u = np.eye(3)[(axis+1) % 3]
                v = np.cross(direction, u)
                faces.append(np.r_[xy, 0.]+half*(direction+np.array([-u-v, u-v, u+v, -u+v])))
    return np.asarray(faces)


def set_shapes(pieces, split):
    # Re-author the visual hull when changing splits. No rigid bodies are
    # integrated during replay, and no per-cell or per-vertex paint is used.
    surfaces = [_faces(xy) for xy in cells(split)]
    for i, (mesh, _, _) in enumerate(pieces):
        faces = surfaces[i % 3]
        points = np.asarray(faces, 'f').reshape(-1, 3)
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr().Set([4]*len(faces))
        mesh.CreateFaceVertexIndicesAttr().Set(list(range(len(points))))
        bounds = np.stack((points.min(axis=0), points.max(axis=0)))
        mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))


def studio(stage):
    UsdLux.DomeLight.Define(stage, '/World/Studio').CreateIntensityAttr(680.)
    sun = UsdLux.DistantLight.Define(stage, '/World/Key')
    sun.CreateIntensityAttr(1150.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-18, 30, 0))
    floor = UsdGeom.Cube.Define(stage, '/World/Floor')
    floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0., 0., FLOOR-.025))
    floor.AddScaleOp().Set(Gf.Vec3f(5., 3., .05))
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(_material(stage, .32, .05, (.07, .07, .07)))
    marker = UsdGeom.Cube.Define(stage, '/World/FrameMarker')
    marker.CreateSizeAttr(1.)
    stamp = marker.AddTranslateOp()
    marker.AddScaleOp().Set(Gf.Vec3f(.030, .030, .002))
    UsdShade.MaterialBindingAPI.Apply(marker.GetPrim()).Bind(_material(stage, 0., 0., (.95, .005, .002)))
    paints = [_material(stage, .27, .22, color) for color in COLORS]
    pieces = []
    for i in range(N):
        for j, paint in enumerate(paints):
            mesh = UsdGeom.Mesh.Define(stage, f'/World/Piece_{i}_{j}')
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(paint)
            turn = mesh.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
            move = mesh.AddTranslateOp()
            mesh.SetXformOpOrder([move, turn])
            pieces.append((mesh, move, turn))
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
        for (_, move, turn), p, q in zip(pieces, positions.reshape(-1, 3), states[..., 3:7].reshape(-1, 4)):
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


def tiles(array):
    """Drop the entire synchronization band, including its projected shadow."""
    return np.stack([array[y:y+SIDE, x:x+SIDE] for x, y in CROP])


def read(path, smoke, hz=1):
    with np.load(path, allow_pickle=False) as src:
        trajectory = src['state']
    anchors = np.arange(HZ//hz, trajectory.shape[1]-1, HZ//hz)
    ticks = (anchors[:, None]-np.array([3, 1, 0])).ravel()
    if smoke:
        ticks = ticks[:6]
    states = trajectory[:N, ticks, :, :7]
    if (not len(ticks) or states.shape != (N, len(ticks), 3, 7) or not np.isfinite(states).all()
            or np.max(abs(states[..., :2])) > .40):
        raise ValueError('Expected at least eight V16 arenas with three pieces and at least one update')
    np.testing.assert_allclose(np.linalg.norm(states[..., 3:7], axis=-1), 1., atol=1e-4)
    return states, ticks


def capture(world, camera, pieces, stamp, marker, states, passes, preview):
    pose(pieces, stamp, marker, states)
    for _ in range(passes):
        world.render()
    for extra in range(25):
        image = camera.get_data('rgb')[0].numpy()[:, :, :3].copy()
        d = camera.get_data('distance_to_image_plane')[0].numpy().reshape(HEIGHT, WIDTH).copy()
        if synchronized(image, d, marker):
            break
        world.render()
    else:
        raise RuntimeError('RGB and optical depth did not synchronize with the requested pose')
    if preview:
        Image.fromarray(np.concatenate((image[:SIDE], image[SIDE+GAP:]))).save(preview)
    background = ~np.isfinite(d) | (d <= 0) | (d >= MAX_DEPTH)
    d[background] = 0.
    image[background] = 0
    depth = tiles(d)
    counts = np.count_nonzero(depth, axis=(1, 2))
    if np.any((counts < 250) | (counts > 18000)):
        raise RuntimeError(f'Unexpected foreground pixel count {counts}')
    return tiles(image), depth, extra


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


class SparseFrames:
    """Tick-major, then tile-major. Raster indices are absolute within a tile."""

    def __init__(self):
        self.ptr = [0]
        self.pixel = bytearray()
        self.color = bytearray()
        self.distance = bytearray()

    def append(self, rgb, depth):
        for tile, d in zip(rgb, depth):
            ids = np.flatnonzero(d).astype(np.uint32)
            self.ptr.append(self.ptr[-1]+len(ids))
            self.pixel.extend(ids.tobytes())
            self.color.extend(tile.reshape(-1, 3)[ids].astype(np.uint8, copy=False).tobytes())
            self.distance.extend(d.ravel()[ids].astype(np.float32, copy=False).tobytes())

    def arrays(self):
        return dict(ptr=np.asarray(self.ptr, np.int64),
                    pixel=np.frombuffer(self.pixel, np.uint32),
                    color=np.frombuffer(self.color, np.uint8).reshape(-1, 3),
                    distance=np.frombuffer(self.distance, np.float32))


def render(data, out, splits, smoke, passes, scan_only=False, hz=1):
    if hz not in (1, 5):
        raise ValueError('Expected 1 or 5 Hz burst frequency')
    world = World(stage_units_in_meters=1., device='cpu', backend='numpy')
    pieces, stamp = studio(omni.usd.get_context().get_stage())
    canonical = np.zeros((N, 3, 7))
    canonical[..., 0] = [-.21, 0., .21]
    canonical[..., 2] = FLOOR+BODY_HEIGHT/2
    canonical[..., 6] = 1.
    set_shapes(pieces, splits[0])
    pose(pieces, stamp, MARKER_X[-1], canonical)
    world.reset()
    camera = CameraSensor('/World/Top', resolution=(HEIGHT, WIDTH),
                          annotators=['rgb', 'distance_to_image_plane'])
    for _ in range(16):
        world.render()
    meta = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                hz=HZ, burst_hz=hz, renders=passes, smoke=smoke, scan_only=scan_only, worlds=list(range(N)),
                atlas_wh=[WIDTH, HEIGHT], tile_px=SIDE, pitch_m=PITCH, z_m=Z,
                storage=('Sparse. For tick index k, tile i use ptr[8*k+i:8*k+i+2] to slice '
                         'pixel (flat tile index), color and distance.' if hz == 5 else
                         'Dense. RGB and depth indexed by tile, tick, row, column.'),
                calibration='Use K_tiles[i] and subtract center[i] from T[:2,3] for tile i. '
                            'T maps right/down/forward camera coordinates to world metres.',
                scan='Tile 0, isolated upright solids, yaw zero. Uniform yellow, red, green paint.',
                synchronization='RGB and depth verified jointly in a discarded 48 px band between rows.',
                depth='Optical-axis metres. Invalid depth and surfaces <=0.5 mm above the floor '
                      'are zeroed in RGB and depth.',
                files={})
    frame = 0
    for split in splits:
        if frame:
            set_shapes(pieces, split)
        scan_images, scan_depths, extra = capture(
            world, camera, pieces, stamp, MARKER_X[frame % len(MARKER_X)], canonical,
            passes+2, out/f'{split}_scan.png')
        frame += 1
        extras = [extra]
        if scan_only:
            source, sha, ticks = None, '', np.empty(0, dtype=int)
        else:
            source = f'{split}.npz'
            states, ticks = read(data/source, smoke, hz)
            sha = digest(data/source)
        sparse = SparseFrames() if hz == 5 else None
        if sparse is None:
            frames = dict(rgb=np.empty((N, len(ticks), SIDE, SIDE, 3), np.uint8),
                          depth=np.empty((N, len(ticks), SIDE, SIDE), np.float32))
        for k, t in enumerate(ticks):
            preview = out/f'{split}_preview.png' if k == 0 else None
            rgb, depth, extra = capture(
                world, camera, pieces, stamp, MARKER_X[frame % len(MARKER_X)],
                states[:, k], passes, preview)
            if sparse is None:
                frames['rgb'][:, k], frames['depth'][:, k] = rgb, depth
            else:
                sparse.append(rgb, depth)
            del rgb, depth
            frame += 1
            extras.append(extra)
            if k % 3 == 2:
                print(f'[RTX] {split} synchronized through tick {t}', flush=True)
        if sparse is not None:
            frames = sparse.arrays()
        dest = out/f'{split}_camera.npz'
        np.savez_compressed(dest, **frames, ticks=ticks, K=K, K_tiles=K_TILES,
                            T=T, center=CENTER, z=Z, hz=HZ, burst_hz=hz, crop_xy=CROP,
                            scan_rgb=scan_images[0], scan_depth=scan_depths[0],
                            max_depth=MAX_DEPTH, source_sha256=sha)
        meta['files'][dest.name] = dict(source=source, source_sha256=sha, ticks=ticks.tolist(),
                                        sha256=digest(dest), bytes=dest.stat().st_size,
                                        scan_extra_passes=extras[0], extra_passes=extras[1:])
        print(f'[RTX] {dest.name} {dest.stat().st_size/1.e6:.2f} MB', flush=True)
        del frames, sparse, scan_images, scan_depths
    (out/'atlas.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n',
                                  encoding='utf8', newline='\n')
