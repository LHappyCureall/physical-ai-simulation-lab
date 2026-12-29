"""V15 contact decisions in a live Isaac Sim scene. Import after SimulationApp startup."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import omni.physics.tensors as tensors
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P, UsdShade

from probe_push.franka_ik import ik, joint_names, qhome
from probe_push.franka_scene import Bench, DT, H, HZ, K, T, TIP, W, build
from .camera import estimate
from .geometry import FLOOR, HEIGHT, MASS, _material, body
from .planner import cases, load_models, plan, tool

PARK = np.array([.305, 0., .200])
LIMIT = 3
FPS = 15
PHASE = ('approach', 'descend', 'push', 'lift', 'park', 'settle')


def _save(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')


def scene(stage, initial):
    base, hand = build(stage)
    stage.RemovePrim('/World/Block')
    table = stage.GetPrimAtPath('/World/Table')
    UsdShade.MaterialBindingAPI.Apply(table).Bind(_material(stage, .32, .05), materialPurpose='physics')
    physics = next(p for p in stage.Traverse() if p.IsA(P.Scene))
    P.Scene(physics).CreateGravityDirectionAttr(Gf.Vec3f(0., 0., -1.))
    P.Scene(physics).CreateGravityMagnitudeAttr(9.81)
    cfg = PhysxSchema.PhysxSceneAPI.Apply(physics)
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateSolverTypeAttr('TGS')
    cfg.CreateEnableStabilizationAttr(False)
    cfg.CreateBounceThresholdAttr(.03)
    for i, pose in enumerate(initial):
        body(stage, f'/World/Body_{i}', i, pose[:3], pose[3:], visual=True)
    return base, hand


def studio(stage):
    """A dashed ring is a visual annotation on the table, without collisions."""
    from probe_push.franka_demo import _studio
    _, camera = _studio(stage)
    stage.RemovePrim('/World/Demo/Goal')
    mat = UsdShade.Material.Get(stage, '/World/Demo/Looks/Ink')
    ring = UsdGeom.Xform.Define(stage, '/World/Demo/Ring').AddTranslateOp()
    for i, angle in enumerate(np.arange(24)*np.pi/12):
        dot = UsdGeom.Cube.Define(stage, f'/World/Demo/Ring/Target_{i}')
        dot.CreateSizeAttr(1.)
        xy = .048*np.array([np.cos(angle), np.sin(angle)])
        dot.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), FLOOR+.0001))
        dot.AddRotateZOp().Set(float(np.degrees(angle)))
        dot.AddScaleOp().Set(Gf.Vec3f(.003, .007, .0002))
        UsdShade.MaterialBindingAPI.Apply(dot.GetPrim()).Bind(mat)
    return camera, ring


class PoseBench(Bench):
    """Use Bench.step for the joint targets. Pose and impulse reads are diagnostic only."""

    def __init__(self, out, renders, initial, record):
        self.out, self.renders = out, renders
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60,
                           device='cpu', backend='numpy')
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        base, hand = scene(stage, initial)
        self.world.reset()
        self.sim = tensors.create_simulation_view('numpy', stage_id=ctx.get_stage_id(), backend='physx')
        self.sim.set_subspace_roots('/')
        self.arm = self.sim.create_articulation_view(base)
        self.bodies = self.sim.create_rigid_body_view('/World/Body_*')
        paths = [f'/World/Body_{i}' for i in range(3)]
        self.neighbors = np.array([[j for j in range(3) if j != i] for i in range(3)])
        filters = [[paths[j] for j in row]+[hand] for row in self.neighbors]
        self.pair = self.sim.create_rigid_contact_view(paths, filters)
        if (self.arm.count, self.bodies.count, self.pair.sensor_count, self.pair.filter_count) != (1, 3, 3, 3):
            raise RuntimeError(f'Unexpected tensor views {self.bodies.prim_paths}, {self.pair.sensor_paths}')
        self.sensor = np.array([paths.index(p) for p in self.pair.sensor_paths])
        self.ids = np.array([paths.index(p) for p in self.bodies.prim_paths])
        self.order_bodies = np.argsort(self.ids)
        np.testing.assert_array_equal(np.sort(self.sensor), np.arange(3))
        np.testing.assert_allclose(self.bodies.get_masses().ravel()[self.order_bodies], MASS, rtol=1e-5)
        self.hand = list(self.arm.shared_metatype.link_names).index('panda_hand')
        self.order = [list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.idx = np.array([0], np.uint32)
        self.cmd = self.arm.get_dof_positions().copy()
        self.home_q = qhome.copy()
        for _ in range(8):
            self.home_q = ik(self.home_q, PARK, 0., TIP)
        self.home_q[7:] = .012
        self.camera = CameraSensor('/World/Top', resolution=(H, W),
                                   annotators=['rgb', 'distance_to_image_plane'])
        self.side = None
        if record:
            (out/'frames').mkdir()
            self.side, self.ring = studio(stage)
        for _ in range(16):
            self.world.render()

    def reset(self, initial, goal):
        """The only state writes are at the beginning of each new physical trial."""
        if self.side is not None:
            self.ring.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), 0.))
        self.q = self.home_q.copy()
        self.cmd[0, self.order] = self.q
        self.arm.set_dof_positions(self.cmd, self.idx)
        self.arm.set_dof_velocities(np.zeros_like(self.cmd), self.idx)
        self.arm.set_dof_position_targets(self.cmd, self.idx)
        indices = np.arange(3, dtype=np.uint32)
        self.bodies.set_transforms(initial[self.ids].astype(np.float32), indices)
        self.bodies.set_velocities(np.zeros((3, 6), np.float32), indices)
        for _ in range(72):
            self.world.step(render=False)
        np.testing.assert_allclose(self.tcp(), PARK, atol=.004)

    def state(self):
        return np.column_stack((self.bodies.get_transforms(), self.bodies.get_velocities()))[self.order_bodies]

    def impulses(self):
        raw = np.empty((3, 3), np.float32)
        raw[self.sensor] = np.linalg.norm(self.pair.get_normal_contact_force_matrix(1.), axis=-1)
        pair = np.zeros_like(raw)
        pair[np.arange(3)[:, None], self.neighbors] = raw[:, :2]
        return np.maximum(pair, pair.T), raw[:, 2].copy()

    def observe(self):
        for _ in range(self.renders):
            self.world.render()
        rgb = self.camera.get_data('rgb')[0].numpy()[:, :, :3].copy()
        depth = self.camera.get_data('distance_to_image_plane')[0].numpy().reshape(H, W).astype(np.float32)
        return estimate(rgb, depth, K, T), rgb, depth


class Trace:
    def __init__(self, bench, record):
        self.bench, self.record = bench, record
        self.frames = {k: [] for k in ('state', 'q', 'tcp', 'contact', 'paddle', 'phase', 'command_id',
                                       'ticks', 'observed', 'rgb', 'depth', 'studio_ticks', 'actions')}
        self.sample()

    def sample(self):
        b, f = self.bench, self.frames
        f['state'].append(b.state())
        f['q'].append(b.arm.get_dof_positions()[0, b.order].copy())
        f['tcp'].append(b.tcp())
        tick = len(f['phase'])
        if self.record and tick % (HZ//FPS) == 0:
            for _ in range(3):
                b.world.render()
            side = b.side.get_data('rgb')[0].numpy()[:, :, :3].copy()
            path = b.out/'frames'/f"{len(f['studio_ticks']):05d}.jpg"
            Image.fromarray(side).save(path, quality=95, subsampling=0)
            f['studio_ticks'].append(tick)

    def step(self, target, phase):
        b, f = self.bench, self.frames
        b.step(target)
        pairs, paddle = b.impulses()
        f['contact'].append(pairs)
        f['paddle'].append(paddle)
        f['phase'].append(PHASE.index(phase))
        f['command_id'].append(len(f['actions'])-1)
        self.sample()

    def glide(self, target, duration, phase):
        origin = self.bench.tcp()
        for t in np.linspace(0., 1., round(HZ*duration)+1)[1:]:
            self.step(origin+(target-origin)*t*t*(3-2*t), phase)
        for _ in range(24):
            self.step(target, phase)

    def stroke(self, cmd):
        cmd = np.asarray(cmd, dtype=float)
        if cmd.shape != (5,) or not np.isfinite(cmd).all() or cmd[4] <= 0:
            raise ValueError('Expected a finite XY stroke with positive duration')
        self.frames['actions'].append(cmd.copy())
        self.glide(np.r_[cmd[:2], PARK[2]], .55, 'approach')
        self.glide(np.r_[cmd[:2], FLOOR+HEIGHT/2], .30, 'descend')
        for k in range(1, round(HZ*(cmd[4]+.16))+1):
            self.step(tool(cmd, k/HZ), 'push' if k/HZ <= cmd[4] else 'lift')
        self.glide(PARK, .7, 'park')
        for _ in range(round(.2*HZ)):
            self.step(PARK, 'settle')

    def measure(self):
        pose, rgb, depth = self.bench.observe()
        self.frames['ticks'].append(len(self.frames['phase']))
        self.frames['rgb'].append(rgb)
        self.frames['depth'].append(depth)
        self.frames['observed'].append(pose.copy())
        return pose

    def save(self, path, initial, goal):
        z = {k: np.asarray(v) for k, v in self.frames.items()}
        for k in ('phase', 'command_id', 'ticks', 'studio_ticks'):
            z[k] = z[k].astype(np.int32)
        for k, shape in [('actions', (5,)), ('contact', (3, 3)), ('paddle', (3,))]:
            z[k] = z[k].reshape(-1, *shape)
        if not all(np.isfinite(z[k]).all() for k in ('state', 'tcp', 'q', 'contact', 'paddle')):
            raise RuntimeError('Nonfinite simulation output')
        np.savez_compressed(path, **z, K=K, T=T, hz=HZ, goal=goal, initial=initial)
        return z


def episode(bench, out, split, case, mode, initial, goal, models):
    name = f'{mode}-{case:03d}'
    bench.reset(initial, goal)
    trace = Trace(bench, bench.side is not None and mode == 'closed' and case == 0)
    observed = trace.measure()
    if case == 0:
        Image.fromarray(trace.frames['rgb'][0]).save(out/f'{name}-initial.png')
    logs, planner_ticks, status = [], [], 'budget'
    commands = []
    for k in range(LIMIT):
        if k == 0 or mode == 'closed':
            if not np.isfinite(observed).all():
                status = 'lost pose'
                break
            decision = plan(observed.copy(), goal.copy(), LIMIT-k, models)
            logs.append(decision)
            planner_ticks.append(trace.frames['ticks'][-1])
            commands = list(decision['commands'])
        if not commands:
            status = 'planner stop'
            break
        trace.stroke(commands.pop(0))
        observed = trace.measure()
    z = trace.save(out/f'{name}.npz', initial, goal)
    result = dict(split=split, mode=mode, case=case, status=status, planner_ticks=planner_ticks,
                  plans=logs, actions=z['actions'].tolist(), ticks=z['ticks'].tolist(),
                  paddle_Ns=z['paddle'].sum(0).tolist(), contact_Ns=z['contact'].sum(0).tolist())
    _save(out/f'{name}.json', result)
    # Ground truth is accessed here only for diagnostics, after all actions are complete.
    distance = np.linalg.norm(z['state'][-1, 0, :2]-goal)
    print(f"[Panda] {name} {status} | {len(z['actions'])} strokes | "
          f"{z['paddle'].sum():.4f} Ns | {distance*1000:.2f} mm", flush=True)
    return name


def run(args):
    selected = list(cases(args.split))[:args.count]
    if not selected:
        raise ValueError('Empty set of Panda layouts')
    models = load_models(args.model)
    bench = PoseBench(args.out, args.renders, np.asarray(selected[0][0]), args.studio)
    recordings = []
    for i, (initial, goal) in enumerate(selected):
        for mode in args.modes:
            recordings.append(episode(bench, args.out, args.split, i, mode, np.asarray(initial),
                                      np.asarray(goal), models))
    report = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                  split=args.split, modes=args.modes, recordings=recordings,
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
                  phases=PHASE, joints=joint_names, stroke_budget=LIMIT,
                  state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
                  actions='Pusher XY start, XY end (world metres), duration (seconds)',
                  depth='Camera-axis distance in metres, T maps camera to world',
                  impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    _save(args.out/'manifest.json', report)
