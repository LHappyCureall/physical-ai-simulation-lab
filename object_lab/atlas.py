"""Replay the first eight V17 worlds on the calibrated V16 RTX atlas.

Only the renderer reads the trajectory or shape identifiers. The camera
archive contains pixels, calibration, timing and a source digest.
"""
import json
import os
from pathlib import Path

import numpy as np

from pose_lab.geometry import FLOOR, HEIGHT, HZ, _material
from unified_lab.shapes import catalog, offsets
from .observations import COLORS, digest, encode, schedule


def read(path, smoke=False, hz=5):
    """Validate that all eight worlds share a single pre-trial shape scan."""
    with np.load(path, allow_pickle=False) as src:
        trajectory, ids = src['state'], src['ids']
    if (trajectory.ndim != 4 or trajectory.shape[0] < 8 or trajectory.shape[-1] != 13
            or trajectory.shape[2] not in (3, 5) or ids.dtype.kind not in 'ui'
            or ids.shape != trajectory.shape[::2] or not np.all(ids[:8] == ids[0])):
        raise ValueError('Expected eight arenas sharing the same ordered 3 or 5 geometries')
    table = catalog()
    if np.any(ids[0] < 0) or np.any(ids[0] >= len(table)):
        raise ValueError('Unknown shape ID')
    layout = tuple(offsets(table[i]) for i in ids[0])
    ticks = schedule(trajectory.shape[1]-1, hz)
    if smoke:
        ticks = ticks[:6]
    states = trajectory[:8, ticks, :, :7]
    if (not len(ticks) or not np.isfinite(states).all() or np.max(abs(states[..., :2])) > .40
            or not np.allclose(np.linalg.norm(states[..., 3:7], axis=-1), 1., atol=1e-4)):
        raise ValueError('Invalid or out-of-bounds replay poses')
    return layout, states, ticks


def _studio(stage, base):
    """Retain the V16 floor, lights, camera and discarded synchronisation band."""
    from pxr import UsdGeom, UsdShade
    original, stamp = base.studio(stage)
    paints = [_material(stage, .27, .22, color) for color in COLORS[3:]]
    pieces = []
    for i in range(base.N):
        pieces.extend(original[3*i:3*i+3])
        for j, paint in enumerate(paints, start=3):
            mesh = UsdGeom.Mesh.Define(stage, f'/World/Piece_{i}_{j}')
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(paint)
            turn = mesh.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
            move = mesh.AddTranslateOp()
            mesh.SetXformOpOrder([move, turn])
            pieces.append((mesh, move, turn))
    return pieces, stamp


def _configure(base, pieces, layout):
    """Bind uniform visual hulls, hiding unused meshes in three-body splits."""
    from pxr import UsdGeom, Vt
    surfaces = [base._faces(xy) for xy in layout]
    active = []
    for i, item in enumerate(pieces):
        mesh = item[0]
        index = i % len(COLORS)
        visible = index < len(layout)
        mesh.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
        if not visible:
            continue
        faces = surfaces[index]
        points = np.asarray(faces, 'f').reshape(-1, 3)
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr().Set([4]*len(faces))
        mesh.CreateFaceVertexIndicesAttr().Set(list(range(len(points))))
        bounds = np.stack((points.min(0), points.max(0)))
        mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
        active.append(item)
    canonical = np.zeros((base.N, len(layout), 7))
    canonical[..., 0] = np.linspace(-.32, .32, len(layout))
    canonical[..., 2] = FLOOR+HEIGHT/2
    canonical[..., 6] = 1.
    return active, canonical


def render(data, out, splits, smoke, passes, scan_only=False, hz=5):
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from unified_lab import atlas as base

    world = World(stage_units_in_meters=1., device='cpu', backend='numpy')
    pieces, stamp = _studio(omni.usd.get_context().get_stage(), base)
    meta = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                hz=HZ, burst_hz=hz, renders=passes, smoke=smoke, scan_only=scan_only,
                worlds=list(range(base.N)), atlas_wh=[base.WIDTH, base.HEIGHT],
                tile_px=base.SIDE, pitch_m=base.PITCH, z_m=base.Z,
                storage='Tick then world. ptr bounds per tile. Lossless unsigned differences '
                        'of raster index, RGB channels and float32 optical depth bits. '
                        'See object_lab.observations.decode.',
                calibration='Use K_tiles[i] and subtract center[i] from T[:2,3] for world i.',
                scan='Tile 0, isolated upright solids, yaw zero. Yellow, red, green, purple, blue.',
                synchronization='RGB and depth verified in a discarded 48 px band between rows.',
                depth='Optical metres. Invalid depth and surfaces <=0.5 mm above floor suppressed.',
                files={})
    frame = 0
    for split in splits:
        source = data/f'{split}.npz'
        sha = digest(source)
        layout, states, ticks = read(source, smoke, hz)
        active, canonical = _configure(base, pieces, layout)
        if frame == 0:
            base.pose(active, stamp, base.MARKER_X[-1], canonical)
            world.reset()
            camera = CameraSensor('/World/Top', resolution=(base.HEIGHT, base.WIDTH),
                                  annotators=['rgb', 'distance_to_image_plane'])
            for _ in range(16):
                world.render()
        scan_images, scan_depths, extra = base.capture(
            world, camera, active, stamp, base.MARKER_X[frame % len(base.MARKER_X)],
            canonical, passes+2, out/f'{split}_scan.png')
        frame += 1
        extras = [extra]
        frames = base.SparseFrames()
        if scan_only:
            ticks = ticks[:0]
        for k, tick in enumerate(ticks):
            preview = out/f'{split}_preview.png' if k == 0 else None
            rgb, depth, extra = base.capture(
                world, camera, active, stamp, base.MARKER_X[frame % len(base.MARKER_X)],
                states[:, k], passes, preview)
            frames.append(rgb, depth)
            frame += 1
            extras.append(extra)
            if k % 3 == 2:
                print(f'[RTX] {split} synchronized through tick {tick}', flush=True)
        dest = out/f'{split}_camera.npz'
        np.savez_compressed(dest, **encode(**frames.arrays()), count=len(layout), ticks=ticks,
                            K=base.K, K_tiles=base.K_TILES, T=base.T, center=base.CENTER,
                            z=base.Z, hz=HZ, burst_hz=hz, crop_xy=base.CROP,
                            scan_rgb=scan_images[0], scan_depth=scan_depths[0],
                            max_depth=base.MAX_DEPTH, source_sha256=sha)
        size = dest.stat().st_size
        meta['files'][dest.name] = dict(source=source.name, source_sha256=sha, ticks=ticks.tolist(),
                                        count=len(layout), sha256=digest(dest), bytes=size,
                                        scan_extra_passes=extras[0], extra_passes=extras[1:])
        print(f'[RTX] {dest.name} {size/1.e6:.2f} MB', flush=True)
        del frames, scan_images, scan_depths
    (out/'atlas.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n',
                                  encoding='utf8', newline='\n')
