"""Full-rate V15 trajectories. PhysX owns all three compound bodies during each trial."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .geometry import FLOOR, HZ, PADDLE, body, surface_box
from .protocol import SPLITS, forces, sample


PITCH = 2.
GRAVITY = 9.81
HALF, THICKNESS, HEIGHT = .38, .05, .55
FLOOR_MAT = (.32, .05)
WALL_MAT = (.24, .30)
BOUNCE = .03
NEIGHBORS = np.array([[1, 2], [0, 2], [0, 1]])


def _stage(initial, paddle, centers, side, walls, layouts=None):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics as P

    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    P.SetStageKilogramsPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(HZ)
    scene = P.Scene.Define(stage, '/World/Physics')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(GRAVITY)
    cfg = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateBroadphaseTypeAttr('MBP')
    cfg.CreateSolverTypeAttr('TGS')
    cfg.CreateEnableStabilizationAttr(False)
    cfg.CreateTimeStepsPerSecondAttr(HZ)
    cfg.CreateEnableCCDAttr(True)
    cfg.CreateBounceThresholdAttr(BOUNCE)
    surface_box(stage, '/World/Table', (0., 0., FLOOR-.025),
                (side*PITCH, side*PITCH, .05), *FLOOR_MAT)
    edge = HALF+THICKNESS/2
    for i, center in enumerate(centers):
        if walls:
            for j, (x, y, dx, dy) in enumerate([
                (-edge, 0., THICKNESS, 2*HALF+2*THICKNESS),
                (edge, 0., THICKNESS, 2*HALF+2*THICKNESS),
                (0., -edge, 2*HALF, THICKNESS),
                (0., edge, 2*HALF, THICKNESS),
            ]):
                surface_box(stage, f'/World/Wall_{i}_{j}', center+[x, y, FLOOR+HEIGHT/2],
                            (dx, dy, HEIGHT), *WALL_MAT)
        tool = surface_box(stage, f'/World/Paddle_{i}', center+paddle[i], PADDLE, 0., 0.)
        P.RigidBodyAPI.Apply(tool).CreateKinematicEnabledAttr(True)
        for j in range(3):
            # Keep actors separated while the tensor views initialize under gravity.
            path = f'/World/Object_{3*i+j}'
            options = {} if layouts is None else dict(layout=layouts[i])
            prim = body(stage, path, j, center+[0., 0., 1.+j*.3], initial[i, j, 3:7], **options)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    return stage


def _order(paths, count):
    ids = np.array([int(p.rsplit('_', 1)[1]) for p in paths])
    np.testing.assert_array_equal(np.sort(ids), np.arange(count))
    return ids


def _batch(initial, paddle, force, walls, layouts=None):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdUtils

    worlds, ticks = force.shape[:2]
    side = int(np.ceil(np.sqrt(worlds)))
    k = np.arange(worlds)
    centers = np.zeros((worlds, 3), 'f')
    centers[:, :2] = PITCH*(np.column_stack((k % side, k // side))-(side-1)/2)
    stage = _stage(initial, paddle[:, 0], centers, side, walls, layouts)
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    sid, dt = key.ToLongInt(), 1./HZ
    sim = get_physx_simulation_interface()
    raw = np.empty((ticks+1, 3*worlds, 13), 'f')
    tcp = np.empty((ticks+1, worlds, 3), 'f')
    contacts = np.empty((ticks, 3*worlds, 3, 3), 'f')
    try:
        sim.attach_stage(sid)
        sim.simulate(dt, 0.)
        sim.fetch_results()
        view = tensors.create_simulation_view('numpy', stage_id=sid, backend='physx')
        view.set_subspace_roots('/')
        bodies = view.create_rigid_body_view('/World/Object_*')
        tools = view.create_rigid_body_view('/World/Paddle_*')
        order = _order(bodies.prim_paths, 3*worlds)
        tool_ids = _order(tools.prim_paths, worlds)
        np.testing.assert_allclose(bodies.get_coms()[:, :3], 0., atol=1.e-5)
        paths = [f'/World/Object_{j}' for j in range(3*worlds)]
        filters = [[paths[3*i+k] for k in NEIGHBORS[j]]+[f'/World/Paddle_{i}']
                   for i in range(worlds) for j in range(3)]
        pairs = view.create_rigid_contact_view(paths, filters)
        if pairs.sensor_count != 3*worlds or pairs.filter_count != 3:
            raise RuntimeError('Unexpected contact sensor layout')
        sensors = _order(pairs.sensor_paths, 3*worlds)
        # Only the initial condition is written to dynamic actors. Each subsequent
        # transition uses commanded forces or a moving kinematic paddle.
        ids = np.arange(3*worlds, dtype=np.uint32)
        pad_ids = np.arange(worlds, dtype=np.uint32)
        state0 = initial.reshape(-1, 13)[order]
        state0[:, :3] += centers[order//3]
        bodies.set_transforms(state0[:, :7], ids)
        bodies.set_velocities(state0[:, 7:], ids)
        targets = np.zeros((ticks+1, worlds, 7), 'f')
        targets[:, :, :3] = (paddle+centers[:, None]).transpose(1, 0, 2)[:, tool_ids]
        targets[:, :, 6] = 1.
        commands = force.transpose(1, 0, 2, 3).reshape(ticks, -1, 3)[:, order].copy()
        moving, forced = np.any(np.diff(paddle, axis=1)), np.any(force)
        for t in range(ticks+1):
            raw[t, :, :7] = bodies.get_transforms()
            raw[t, :, 7:] = bodies.get_velocities()
            tcp[t] = tools.get_transforms()[:, :3]
            if t == ticks:
                break
            if moving:
                tools.set_kinematic_targets(targets[t+1], pad_ids)
            if forced:
                bodies.apply_forces_and_torques_at_position(commands[t], None, None, ids, True)
            sim.simulate(dt, (t+1)*dt)
            sim.fetch_results()
            contacts[t] = pairs.get_normal_contact_force_matrix(1.)
        del pairs, tools, bodies, view
    finally:
        sim.detach_stage()
        cache.Erase(key)

    state = raw[:, np.argsort(order)].reshape(ticks+1, worlds, 3, 13).transpose(1, 0, 2, 3)
    state[..., :3] -= centers[:, None, None]
    tcp = tcp[:, np.argsort(tool_ids)].transpose(1, 0, 2)-centers[:, None]
    # Keep q and -q on a continuous branch, initially aligned to the requested pose.
    q = state[..., 3:7]
    dots = np.sum(q[:, 1:]*q[:, :-1], axis=-1)
    align = np.sum(q[:, :1]*initial[:, None, :, 3:7], axis=-1)
    q *= np.cumprod(np.where(np.concatenate((align, dots), axis=1) < 0, -1., 1.), axis=1)[..., None]
    normal = np.linalg.norm(contacts[:, np.argsort(sensors)], axis=-1)
    normal = normal.reshape(ticks, worlds, 3, 3).transpose(1, 0, 2, 3)
    pair = np.zeros_like(normal)
    pair[:, :, np.arange(3)[:, None], NEIGHBORS] = normal[..., :2]
    # Reciprocal reports describe the same contacts. Exclude the floor and walls.
    pair = np.maximum(pair, pair.swapaxes(-1, -2))
    push = normal[..., 2]
    if not all(np.isfinite(d).all() for d in (state, tcp, pair, push)):
        raise RuntimeError('Invalid physical state or contact impulse')
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1., atol=1.e-4)
    if np.max(abs(state[..., :2])) > (.5 if walls else .90):
        raise RuntimeError('Body escaped its independent arena')
    if np.max(abs(tcp-paddle)) > 1.e-4:
        raise RuntimeError(f'Kinematic target missed by {np.max(abs(tcp-paddle)):.6f} m')
    return state, tcp, pair, push


def _stats(initial, state, tcp, pair, push, paddle):
    return dict(initial_pos_m=float(np.linalg.norm(state[:, 0, :, :3]-initial[..., :3], axis=-1).max()),
                initial_quat_max=float(abs(state[:, 0, :, 3:7]-initial[..., 3:7]).max()),
                initial_vel_max=float(abs(state[:, 0, :, 7:]-initial[..., 7:]).max()),
                tcp_error_m=float(np.linalg.norm(tcp-paddle, axis=-1).max()),
                peak_speed_m_s=float(np.linalg.norm(state[..., 7:10], axis=-1).max()),
                peak_omega_rad_s=float(np.linalg.norm(state[..., 10:], axis=-1).max()),
                pair_worlds=int((pair > 1.e-5).any((1, 2, 3)).sum()),
                pushed_worlds=int((push > 1.e-5).any((1, 2)).sum()))


def generate(out, splits, batch_size=32, smoke=False, *, experiment=None):
    meta = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                physics_hz=HZ, batch_size=batch_size, smoke=smoke, gravity_m_s2=GRAVITY,
                solver='TGS', device='cpu', ccd=True, bounce_threshold_m_s=BOUNCE,
                floor_z_m=FLOOR, floor_friction_restitution=FLOOR_MAT,
                tumbling_half_width_m=HALF, wall_height_m=HEIGHT, wall_thickness_m=THICKNESS,
                wall_friction_restitution=WALL_MAT, paddle_size_m=list(PADDLE),
                state=['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'],
                units='SI, angular velocities in rad/s. Arena-relative world axes, absolute z.',
                timing='force[t] at COM and paddle[t+1] target advance state[t] to state[t+1].',
                tcp='Measured kinematic paddle positions at state ticks.',
                impulses='pair[t] object pairs, push[t] paddle to objects. Magnitudes of net normal impulses in N s.',
                files={})
    for split in splits:
        worlds, ticks = (SPLITS if experiment is None else experiment.SPLITS)[split]
        initial, paddle = (sample if experiment is None else experiment.sample)(split)
        force = (forces if experiment is None else experiment.forces)(split)
        if (initial.shape != (worlds, 3, 13) or paddle.shape != (worlds, ticks+1, 3)
                or force.shape != (worlds, ticks, 3, 3)
                or not all(np.isfinite(d).all() for d in (initial, paddle, force))):
            raise ValueError(f'Unexpected sample for {split}')
        if smoke:
            worlds = min(worlds, 3)
        initial, paddle, force = (np.asarray(d[:worlds], dtype='f') for d in (initial, paddle, force))
        walls = not split.startswith('arm')
        state = np.empty((worlds, ticks+1, 3, 13), 'f')
        tcp = np.empty_like(paddle)
        pair = np.empty((worlds, ticks, 3, 3), 'f')
        push = np.empty((worlds, ticks, 3), 'f')
        for start in range(0, worlds, batch_size):
            stop = min(start+batch_size, worlds)
            sl = slice(start, stop)
            layouts = None if experiment is None else experiment.layouts(split, start, stop)
            state[sl], tcp[sl], pair[sl], push[sl] = _batch(initial[sl], paddle[sl], force[sl], walls, layouts)
            info = _stats(initial[sl], state[sl], tcp[sl], pair[sl], push[sl], paddle[sl])
            print(f"[PhysX] {split} {stop}/{worlds} | pairs {info['pair_worlds']} | "
                  f"pushes {info['pushed_worlds']} | initial {info['initial_pos_m']*1000:.4f} mm | "
                  f"tcp {info['tcp_error_m']*1000:.4f} mm", flush=True)
        path = out/f'{split}.npz'
        np.savez_compressed(path, state=state, paddle=paddle, tcp=tcp, force=force, pair=pair, push=push)
        with path.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        meta['files'][path.name] = dict(worlds=worlds, ticks=ticks, walls=walls, sha256=sha,
                                         **_stats(initial, state, tcp, pair, push, paddle))
        (out/'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n',
                                         encoding='utf8', newline='\n')
