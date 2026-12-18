"""V17 CPU PhysX recordings. A probe and a rollout share assets but no solver state."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from pose_lab.geometry import FLOOR, HZ, PADDLE, surface_box
from pose_lab.physx import (BOUNCE, FLOOR_MAT, GRAVITY, HALF, HEIGHT, PITCH,
                            THICKNESS, WALL_MAT, _order, _stats)
from unified_lab.shapes import catalog, offsets
from .geometry import body
from .protocol import make


def _continuous_material(stage, prim, idx, friction):
    # The original discrete protocol shares materials at 0.001 resolution.
    # Continuous estimates must never alias an earlier body's rounded key.
    from pxr import PhysxSchema, UsdPhysics as P, UsdShade
    material = UsdShade.Material.Define(stage, f'/World/EstimatedMaterial_{idx}')
    api = P.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(float(friction))
    api.CreateDynamicFrictionAttr(float(friction))
    api.CreateRestitutionAttr(.22)
    mix = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    mix.CreateFrictionCombineModeAttr('average')
    mix.CreateRestitutionCombineModeAttr('average')
    for tile in prim.GetChildren():
        UsdShade.MaterialBindingAPI.Apply(tile).Bind(material, materialPurpose='physics')


def _stage(sample, centers, side, walls, continuous=False):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics as P

    layouts = tuple(map(offsets, catalog()))
    n = sample['ids'].shape[1]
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
        tool = surface_box(stage, f'/World/Paddle_{i}', center+sample['probe_paddle'][i, 0], PADDLE, 0., 0.)
        P.RigidBodyAPI.Apply(tool).CreateKinematicEnabledAttr(True)
        for j in range(n):
            # Separate actors above the arena during the warm-up tick.
            path = f'/World/Object_{n*i+j}'
            mass, friction = sample['props'][i, j]
            shape = layouts[sample['ids'][i, j]]
            prim = body(stage, path, j, center+[0., 0., 1.+j*.3], sample['probe0'][i, j, 3:7],
                        shape, float(mass), float(friction))
            if continuous:
                _continuous_material(stage, prim, n*i+j, friction)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    return stage


def _neighbors(n):
    return np.array([[k for k in range(n) if k != j] for j in range(n)])


def _unpack(contacts, sensors, worlds, n, neighbors):
    # Sensor paths and body paths can have different permutations. Each filter
    # row contains local peers in increasing order and the local paddle last.
    normal = np.sqrt(np.einsum('...i,...i->...', contacts, contacts))
    normal = normal[:, np.argsort(sensors)].reshape(-1, worlds, n, n).transpose(1, 0, 2, 3)
    pair = np.zeros_like(normal)
    pair[:, :, np.arange(n)[:, None], neighbors] = normal[..., :-1]
    np.maximum(pair, pair.swapaxes(-1, -2), out=pair)
    return pair, normal[..., -1]


def _episode(sid, initial, paddle, force, props, centers, walls):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface

    worlds, ticks, n, _ = force.shape
    count = worlds*n
    dt = 1./HZ
    neighbors = _neighbors(n)
    paths = [f'/World/Object_{j}' for j in range(count)]
    filters = [[paths[n*i+k] for k in neighbors[j]]+[f'/World/Paddle_{i}']
               for i in range(worlds) for j in range(n)]
    raw = np.empty((ticks+1, count, 13), 'f')
    tcp = np.empty((ticks+1, worlds, 3), 'f')
    contacts = np.empty((ticks, count, n, 3), 'f')
    sim = get_physx_simulation_interface()
    try:
        sim.attach_stage(sid)
        sim.simulate(dt, 0.)
        sim.fetch_results()
        view = tensors.create_simulation_view('numpy', stage_id=sid, backend='physx')
        view.set_subspace_roots('/')
        bodies = view.create_rigid_body_view('/World/Object_*')
        tools = view.create_rigid_body_view('/World/Paddle_*')
        order = _order(bodies.prim_paths, count)
        tool_ids = _order(tools.prim_paths, worlds)
        np.testing.assert_allclose(bodies.get_coms()[:, :3], 0., atol=1.e-5)
        np.testing.assert_allclose(bodies.get_masses().ravel(), props[..., 0].ravel()[order], rtol=1.e-5)

        ids = np.arange(count, dtype=np.uint32)
        pad_ids = np.arange(worlds, dtype=np.uint32)
        targets = np.zeros((ticks+1, worlds, 7), 'f')
        targets[..., :3] = (paddle+centers[:, None]).transpose(1, 0, 2)[:, tool_ids]
        targets[..., 6] = 1.
        # Main and probe strokes can have different start poses. Move the
        # paddle before seeding the actual bodies, then clear tool velocity.
        tools.set_kinematic_targets(targets[0], pad_ids)
        for step in (1, 2):
            sim.simulate(dt, step*dt)
            sim.fetch_results()

        pairs = view.create_rigid_contact_view(paths, filters)
        if pairs.sensor_count != count or pairs.filter_count != n:
            raise RuntimeError('Unexpected contact sensor layout')
        sensors = _order(pairs.sensor_paths, count)
        seed = initial.reshape(-1, 13)[order].astype('f')
        seed[:, :3] += centers[order//n]
        bodies.set_transforms(seed[:, :7], ids)
        bodies.set_velocities(seed[:, 7:], ids)
        active = np.any(force, axis=(0, 2, 3))
        if active.any():
            commands = np.ascontiguousarray(force.transpose(1, 0, 2, 3).reshape(ticks, count, 3)[:, order], 'f')
        moving = np.any(paddle[:, 1:] != paddle[:, :-1])
        for t in range(ticks+1):
            raw[t, :, :7] = bodies.get_transforms()
            raw[t, :, 7:] = bodies.get_velocities()
            tcp[t] = tools.get_transforms()[:, :3]
            if t == ticks:
                break
            if moving:
                tools.set_kinematic_targets(targets[t+1], pad_ids)
            if active[t]:
                bodies.apply_forces_and_torques_at_position(commands[t], None, None, ids, True)
            sim.simulate(dt, (t+3)*dt)
            sim.fetch_results()
            contacts[t] = pairs.get_normal_contact_force_matrix(1.)
        del pairs, tools, bodies, view
    finally:
        sim.detach_stage()

    state = raw[:, np.argsort(order)].reshape(ticks+1, worlds, n, 13).transpose(1, 0, 2, 3)
    state[..., :3] -= centers[:, None, None]
    tcp = tcp[:, np.argsort(tool_ids)].transpose(1, 0, 2)-centers[:, None]
    q = state[..., 3:7]
    dots = np.sum(q[:, 1:]*q[:, :-1], axis=-1)
    align = np.sum(q[:, :1]*initial[:, None, :, 3:7], axis=-1)
    q *= np.cumprod(np.where(np.concatenate((align, dots), axis=1) < 0, -1., 1.), axis=1)[..., None]
    pair, push = _unpack(contacts, sensors, worlds, n, neighbors)
    if not all(np.isfinite(d).all() for d in (state, tcp, pair, push)):
        raise RuntimeError('Nonfinite physical state or impulse')
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1., atol=1.e-4)
    np.testing.assert_allclose(state[:, 0], initial, atol=1.e-4, rtol=1.e-5)
    if np.max(abs(state[..., :2])) > (.5 if walls else .90) or np.min(state[..., 2]) < FLOOR-.01:
        raise RuntimeError('Object escaped its independent arena')
    if np.max(abs(tcp-paddle)) > 1.e-4:
        raise RuntimeError(f'Kinematic target missed by {np.max(abs(tcp-paddle)):.6f} m')
    return state, tcp, pair, push


def _batch(sample, walls, continuous=False):
    worlds = len(sample['ids'])
    side = int(np.ceil(np.sqrt(worlds)))
    k = np.arange(worlds)
    centers = np.zeros((worlds, 3), 'f')
    centers[:, :2] = PITCH*(np.column_stack((k % side, k // side))-(side-1)/2)
    stage = _stage(sample, centers, side, walls, continuous)
    # Detach and rebuild the CPU physics scene between episodes to discard
    # constraint warm starts, sleeping islands and cached contact reports.
    from pxr import UsdUtils
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    try:
        for prefix, seed in [('probe_', 'probe0'), ('', 'state0')]:
            initial, paddle, force = sample[seed], sample[prefix+'paddle'], sample[prefix+'force']
            outputs = _episode(key.ToLongInt(), initial, paddle, force, sample['props'], centers, walls)
            for name, values in zip(('state', 'tcp', 'pair', 'push'), outputs):
                sample[prefix+name][:] = values
            yield _stats(initial, *outputs, paddle)
    finally:
        cache.Erase(key)


def _prepare(split, smoke, estimated=None):
    data = make(split)
    if estimated is not None:
        data['props'] = estimated
    data = {k: np.asarray(v)[:3 if smoke else None] for k, v in data.items()}
    worlds, ticks, n, _ = data['force'].shape
    if not (worlds > 0 and ticks > 0 and 2 <= n <= 8):
        raise ValueError(f'Invalid arena dimensions for {split}')
    expected = dict(ids=(worlds, n), props=(worlds, n, 2))
    for prefix, seed, length in [('probe_', 'probe0', HZ), ('', 'state0', ticks)]:
        expected[seed] = (worlds, n, 13)
        expected[prefix+'force'] = (worlds, length, n, 3)
        expected[prefix+'paddle'] = (worlds, length+1, 3)
        expected[prefix+'cmd'] = (worlds, 5)
    for key, shape in expected.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f'Invalid {key} for {split}, expected finite {shape}')
    ids, props = data['ids'], data['props']
    if (ids.dtype.kind not in 'ui' or ids.min() < 0 or ids.max() >= len(catalog())
            or props[..., 0].min() <= 0 or props[..., 1].min() < 0):
        raise ValueError(f'Invalid geometry, mass or friction in {split}')
    for prefix, length in [('probe_', HZ), ('', ticks)]:
        data[prefix+'state'] = np.empty((worlds, length+1, n, 13), 'f')
        data[prefix+'tcp'] = np.empty((worlds, length+1, 3), 'f')
        data[prefix+'pair'] = np.empty((worlds, length, n, n), 'f')
        data[prefix+'push'] = np.empty((worlds, length, n), 'f')
    return data


def _combine(rows):
    return {k: (sum if k.endswith('_worlds') else max)(r[k] for r in rows) for k in rows[0]}


def generate(out, splits, batch_size=48, smoke=False, *, reidentified=None):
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
                props=['mass_kg', 'friction'], ids='Shape catalog indices, one per object.',
                probe='Independent one-second trial first. Same USD stage, fresh PhysX scene before rollout.',
                files={})
    for split in splits:
        estimated = None
        if reidentified is not None:
            from spatial_lab.engine import estimate
            estimated, provenance = estimate(reidentified, split)
        data = _prepare(split, smoke, estimated)
        worlds, ticks, n, _ = data['force'].shape
        walls = not split.startswith('arm')
        stats, probes = [], []
        for start in range(0, worlds, batch_size):
            stop = min(start+batch_size, worlds)
            sample = {k: v[start:stop] for k, v in data.items()}
            probe, main = _batch(sample, walls, continuous=estimated is not None)
            probes.append(probe)
            stats.append(main)
            print(f"[PhysX] {split} {stop}/{worlds} | {n} bodies | pairs {main['pair_worlds']} | "
                  f"pushes {main['pushed_worlds']} | probes {probe['pushed_worlds']} | "
                  f"initial {main['initial_pos_m']*1000:.4f} mm", flush=True)
        path = out/f'{split}.npz'
        np.savez_compressed(path, **data)
        with path.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        meta['files'][path.name] = dict(worlds=worlds, objects=n, ticks=ticks, probe_ticks=HZ,
                                        walls=walls, sha256=sha, bytes=path.stat().st_size,
                                        probe=_combine(probes), **_combine(stats))
        if estimated is not None:
            meta['files'][path.name]['reidentified'] = provenance
        (out/'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n',
                                         encoding='utf8', newline='\n')
        del sample, data
