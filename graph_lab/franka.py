"""V14 Panda launch. Import only after SimulationApp startup.

The arm uses the original position drives and IK. A fitted RGB-D sphere centre
sets its approach. Only arm drive targets change after bench initialization.
"""
import json
import os
from pathlib import Path

import numpy as np
import omni.physics.tensors as tensors
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P

from impact_lab.protocol import DRAG, RESTITUTION, WALL_E
from probe_push.franka_ik import ik, joint_names, qhome
from probe_push.franka_scene import Bench, DT, H, HOME, HZ, K, T, TIP, W, build
from probe_push.franka_trials import glide
from visual_lab.franka import CENTER, LIFT, SPAN, SPEED, STROKE_STEPS, _box, _surface, _target
from visual_lab.spec import COLORS, FPS, LIMIT
from visual_lab.vision import _colours

RADIUS = .028
Z = .10+RADIUS
XY = np.array([[.467, 0.], [.665, .030], [.665, -.030], [.77, .065]])
ATTRS = np.array([[.28, RADIUS, 1], [.16, RADIUS, 2],
                  [.22, RADIUS, 0], [.25, RADIUS, 1]], dtype=np.float32)
STRIDE = HZ//FPS


def arena(stage):
    base, hand = build(stage)
    stage.RemovePrim('/World/Block')
    stage.RemovePrim('/World/Table')
    scene = next(p for p in stage.Traverse() if p.IsA(P.Scene))
    cfg = PhysxSchema.PhysxSceneAPI.Apply(scene)
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateSolverTypeAttr('TGS')
    cfg.CreateEnableStabilizationAttr(False)
    cfg.CreateBounceThresholdAttr(.03)
    cfg.CreateEnableCCDAttr(True)
    table = _box(stage, 'Table', (.665, 0, .08), (1., .58, .04))
    _surface(stage, table, (.065, .095, .12))
    x, y = LIMIT
    for i, (dx, dy, sx, sy) in enumerate([
        (-x-.008, 0., .016, 2*y+.032), (x+.008, 0., .016, 2*y+.032),
        (0., -y-.008, 2*x, .016), (0., y+.008, 2*x, .016),
    ]):
        wall = _box(stage, f'Rail_{i}', (CENTER[0]+dx, CENTER[1]+dy, Z), (sx, sy, 2*RADIUS))
        _surface(stage, wall, (.25, .32, .38), 0., WALL_E)
    for i, (mass, radius, material) in enumerate(ATTRS):
        shape = UsdGeom.Sphere.Define(stage, f'/World/Body_{i}')
        shape.CreateRadiusAttr(float(radius))
        shape.AddTranslateOp().Set(Gf.Vec3d(float(XY[i, 0]), float(XY[i, 1]), Z))
        prim = _surface(stage, shape, COLORS[i], 0., RESTITUTION[int(material)])
        P.RigidBodyAPI.Apply(prim)
        P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateDisableGravityAttr(True)
        body.CreateEnableCCDAttr(True)
        body.CreateLockedPosAxisAttr(4)
        body.CreateLockedRotAxisAttr(7)
        body.CreateSleepThresholdAttr(0.)
        body.CreateLinearDampingAttr(DRAG)
        body.CreateAngularDampingAttr(0.)
        body.CreateSolverPositionIterationCountAttr(8)
        body.CreateSolverVelocityIterationCountAttr(4)
    return base, hand


def aim(rgb, depth):
    """Recover the yellow sphere's XY by fitting its depth points at known Z."""
    mask = _colours(rgb.reshape(-1, 3)).reshape(H, W) == 1
    world_z = T[2, 3]-depth
    row, col = np.nonzero(mask & (world_z > Z-.006) & (world_z < Z+RADIUS+.003))
    if len(row) < 60:
        raise RuntimeError(f'Cannot aim the paddle. Only {len(row)} yellow surface points.')
    rays = np.column_stack([col, row, np.ones(len(row))]) @ np.linalg.inv(K).T
    points = (rays*depth[row, col, None]) @ T[:3, :3].T + T[:3, 3]
    xy = np.median(points[:, :2], axis=0)
    for _ in range(8):
        delta = points-np.array([*xy, Z])
        distance = np.maximum(np.linalg.norm(delta, axis=1), 1.e-8)
        residual = distance-RADIUS
        jac = delta[:, :2]/distance[:, None]
        w = jac.T/(1+(residual/.002)**2)
        xy += np.linalg.solve(w @ jac, w @ residual)
    if not np.isfinite(xy).all() or np.median(abs(residual)) > .003:
        raise RuntimeError('Yellow depth does not fit the prescribed sphere')
    return xy


class ForkBench(Bench):
    def __init__(self, out, renders, studio):
        self.out, self.renders = out, renders
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60,
                           device='cpu', backend='numpy')
        ctx = omni.usd.get_context()
        base, hand = arena(ctx.get_stage())
        self.world.reset()
        self.sim = tensors.create_simulation_view('numpy', stage_id=ctx.get_stage_id(), backend='physx')
        self.sim.set_subspace_roots('/')
        self.arm = self.sim.create_articulation_view(base)
        self.bodies = self.sim.create_rigid_body_view('/World/Body_*')
        paths = [f'/World/Body_{i}' for i in range(4)]
        self.neighbors = np.array([[j for j in range(4) if j != i] for i in range(4)])
        filters = [[paths[j] for j in row] + [hand] for row in self.neighbors]
        self.pair = self.sim.create_rigid_contact_view(paths, filters)
        if (self.arm.count, self.bodies.count, self.pair.sensor_count, self.pair.filter_count) != (1, 4, 4, 4):
            raise RuntimeError('Expected one arm, four spheres and four impulse filters per sphere')
        self.sensor = np.array([paths.index(p) for p in self.pair.sensor_paths])
        self.body_order = np.argsort([paths.index(p) for p in self.bodies.prim_paths])
        np.testing.assert_array_equal(np.sort(self.sensor), np.arange(4))
        np.testing.assert_allclose(self.bodies.get_masses().ravel()[self.body_order], ATTRS[:, 0], rtol=1e-5)
        self.hand = list(self.arm.shared_metatype.link_names).index('panda_hand')
        self.order = [list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.idx = np.array([0], np.uint32)
        self.cmd = self.arm.get_dof_positions().copy()
        self.q = qhome.copy()
        for _ in range(8):
            self.q = ik(self.q, HOME + [0., 0., LIFT], 0., TIP)
        self.q[7:] = .012
        self.cmd[0, self.order] = self.q
        self.arm.set_dof_positions(self.cmd, self.idx)
        self.arm.set_dof_velocities(np.zeros_like(self.cmd), self.idx)
        self.arm.set_dof_position_targets(self.cmd, self.idx)
        for _ in range(60):
            self.world.step(render=False)
        self.camera = CameraSensor('/World/Top', resolution=(H, W),
                                   annotators=['rgb', 'distance_to_image_plane'])
        self.side = None
        if studio:
            from probe_push.franka_demo import _studio
            (out/'frames').mkdir()
            _, self.side = _studio(ctx.get_stage())
            ctx.get_stage().RemovePrim('/World/Demo/Goal')
        for _ in range(16):
            self.world.render()

    def observe(self, frame=None):
        for _ in range(self.renders if frame is not None else 6):
            self.world.render()
        rgb = self.camera.get_data('rgb')[0].numpy()[:, :, :3].copy()
        depth = self.camera.get_data('distance_to_image_plane')[0].numpy().reshape(H, W).astype(np.float32)
        if self.side is not None and frame is not None:
            side = self.side.get_data('rgb')[0].numpy()[:, :, :3].copy()
            Image.fromarray(side).save(self.out/'frames'/f'{frame:05d}.jpg', quality=95, subsampling=0)
        return rgb, depth

    def state(self):
        pose = self.bodies.get_transforms()[self.body_order]
        vel = self.bodies.get_velocities()[self.body_order]
        if np.max(abs(pose[:, 2]-Z)) > 1.e-5:
            raise RuntimeError('Out-of-plane sphere motion')
        return np.column_stack((pose[:, :2]-CENTER, vel[:, :2])).astype(np.float32)

    def impulses(self):
        impulse = np.zeros((4, 4), np.float32)
        impulse[self.sensor] = np.linalg.norm(self.pair.get_normal_contact_force_matrix(1.), axis=-1)
        pairs = np.zeros_like(impulse)
        pairs[np.arange(4)[:, None], self.neighbors] = impulse[:, :3]
        return np.maximum(pairs, pairs.T), impulse[:, 3].copy()


def launch(out, renders, tail, studio):
    bench = ForkBench(out, renders, studio)
    rgb, depth = bench.observe()
    intrinsics = dict(K=K, T=T, center=CENTER, z=Z, attrs=ATTRS, limit=LIMIT, palette=COLORS)
    Image.fromarray(rgb).save(out/'initial.png')
    np.savez_compressed(out/'initial.npz', rgb=rgb, depth=depth, **intrinsics)
    x, y = aim(rgb, depth)
    start = np.array([x-RADIUS-.012-.048, y, Z])
    above = start + [0., 0., LIFT]
    glide(bench, bench.tcp(), above, .40, None, 'approach')
    glide(bench, bench.tcp(), start, .25, None, 'descend')
    print('Ready at', bench.tcp(), 'target', start, 'aim', x, y, flush=True)
    np.testing.assert_allclose(bench.state()[:, :2], XY-CENTER, atol=.0002)
    np.testing.assert_allclose(bench.tcp(), start, atol=.003)

    samples = {k: [] for k in ('state', 'q', 'tcp', 'contact', 'paddle', 'ticks', 'rgb', 'depth')}
    last = None
    for tick in range((tail+60)*STRIDE+1):
        if tick:
            bench.step(_target(start, tick))
            pairs, hand = bench.impulses()
            samples['contact'].append(pairs)
            samples['paddle'].append(hand)
            if hand.sum() > 1.e-7:
                last = tick
                print('Paddle impulse at state', last, hand, flush=True)
            if (pairs > 1.e-7).sum(1).max() >= 2:
                print('Shared impulse at state', tick, pairs, flush=True)
        samples['state'].append(bench.state())
        samples['q'].append(bench.arm.get_dof_positions()[0, bench.order].copy())
        samples['tcp'].append(bench.tcp())
        if tick % STRIDE:
            continue
        frame = tick//STRIDE
        rgb, depth = bench.observe(frame)
        samples['ticks'].append(tick)
        samples['rgb'].append(rgb)
        samples['depth'].append(depth)
        if last is None and frame >= FPS:
            raise RuntimeError('No launch impulse within one second')
        if frame % FPS == 0:
            print(f'Frame {frame}, physics tick {tick}', flush=True)
        if last is not None and tick >= last+tail*STRIDE:
            break
    else:
        raise RuntimeError('Sustained paddle contact')
    arrays = {k: np.asarray(v) for k, v in samples.items()}
    if not np.isfinite(arrays['state']).all() or (abs(arrays['state'][..., :2]) > LIMIT).any():
        raise RuntimeError('Nonfinite state or sphere centre outside the arena')
    arrays.update(**intrinsics, hz=HZ, fps=FPS, last_contact=last)
    np.savez_compressed(out/'arm.npz', **arrays)
    shared = ((arrays['contact'] > 1.e-7).sum(2) >= 2).any(1)
    config = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                  hz=HZ, fps=FPS, frames=frame+1, renders=renders, studio=studio, tail=tail,
                  last_contact=int(last), aim_world_xy=[float(x), float(y)], tcp_start_world=start.tolist(),
                  speed_mps=SPEED, stroke_m=SPAN, stroke_ticks=STROKE_STEPS, q_names=joint_names,
                  state=['x', 'y', 'vx', 'vy'], attrs=['mass_kg', 'radius_m', 'material_id'],
                  impulses='contact and paddle at t advance state t to t+1, magnitudes in N s',
                  coordinates='state local, TCP and camera T world, depth along the optical axis in metres',
                  paddle_Ns=float(arrays['paddle'].sum()), pairs_Ns=arrays['contact'].sum(0).tolist(),
                  shared_impulse_states=(np.flatnonzero(shared)+1).tolist())
    (out/'launch.json').write_text(json.dumps(config, indent=2, allow_nan=False)+'\n',
                                   encoding='utf8', newline='\n')
    print('Launch complete', config, flush=True)
