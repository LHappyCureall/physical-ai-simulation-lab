"""V16 scan and closed-loop decisions in a live Isaac Sim scene. Import after SimulationApp startup."""
import hashlib
import os
from pathlib import Path

import numpy as np
import omni.physics.tensors as tensors
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, PhysxSchema, UsdPhysics as P, UsdShade

from probe_push.franka_ik import ik, joint_names, qhome
from probe_push.franka_scene import DT, H, HZ, K, T, TIP, W, build
from pose_lab.arm import FPS, LIMIT, PARK, PHASE, PoseBench, Trace, _save, studio
from pose_lab.geometry import FLOOR, HEIGHT, MASS, _material
from pose_lab.planner import cases
from .planner import load_models, plan
from .shapes import body, cells
from .vision import estimate, scan


def scene(stage, initial, layout):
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
        body(stage, f'/World/Body_{i}', i, pose[:3], pose[3:], layout, visual=True)
    return base, hand


class ScanBench(PoseBench):
    """Use Bench.step for the joint targets. Pose and impulse reads are diagnostic only."""

    def __init__(self, out, renders, initial, layout, record):
        self.out, self.renders = out, renders
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60,
                           device='cpu', backend='numpy')
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        base, hand = scene(stage, initial, layout)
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

    def pixels(self):
        for _ in range(self.renders):
            self.world.render()
        rgb = self.camera.get_data('rgb')[0].numpy()[:, :, :3].copy()
        depth = self.camera.get_data('distance_to_image_plane')[0].numpy().reshape(H, W).astype(np.float32)
        return rgb, depth

    def calibrate(self, initial):
        """A single overhead RGB-D exposure of separated upright pieces at zero yaw."""
        self.reset(initial, [1.09, .18])  # Move the optional display ring out of the camera view.
        rgb, depth = self.pixels()
        Image.fromarray(rgb).save(self.out/'scan.png')
        inferred = scan(rgb, depth, K, T)
        if len(inferred) != 3 or any(x.ndim != 2 or x.shape[1] != 2 or not len(x)
                                    or not np.isfinite(x).all() for x in inferred):
            raise ValueError('Failed to recover three shapes from the scan')
        source = self.out/'scan.npz'
        np.savez_compressed(source, rgb=rgb, depth=depth, K=K, T=T,
                            **{f'cells_{i}': x for i, x in enumerate(inferred)})
        self.inferred = inferred
        print('[Scan] tiles', [len(x) for x in inferred], flush=True)
        return hashlib.sha256(source.read_bytes()).hexdigest()

    def observe(self):
        rgb, depth = self.pixels()
        return estimate(rgb, depth, K, T, self.inferred, tabletop=True), rgb, depth


def episode(bench, out, split, case, mode, initial, goal, models):
    name = f'{mode}-{case:03d}'
    bench.reset(initial, goal)
    trace = Trace(bench, bench.side is not None and mode == 'guarded' and case == 0)
    observed = trace.measure()
    if case == 0:
        Image.fromarray(trace.frames['rgb'][0]).save(out/f'{name}-initial.png')
    logs, planner_ticks, status = [], [], 'budget'
    commands = []
    for k in range(LIMIT):
        if k == 0 or mode != 'open':
            if not np.isfinite(observed).all():
                status = 'lost pose'
                break
            options = dict(guarded=True, incumbent=commands) if mode == 'guarded' else {}
            decision = plan(observed.copy(), goal.copy(), LIMIT-k, models, bench.inferred, **options)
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
    initial_scan = np.zeros((3, 7))
    initial_scan[:, 0] = [.385, .52, .655]
    initial_scan[:, 2] = FLOOR+HEIGHT/2+.0001
    initial_scan[:, 6] = 1.
    bench = ScanBench(args.out, args.renders, initial_scan, cells('arm'+args.split), args.studio)
    scan_sha = bench.calibrate(initial_scan)
    recordings = []
    for i, (initial, goal) in enumerate(selected):
        for mode in args.modes:
            recordings.append(episode(bench, args.out, args.split, i, mode, np.asarray(initial),
                                      np.asarray(goal), models))
    report = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                  split=args.split, modes=args.modes, recordings=recordings,
                  scan_sha256=scan_sha, scan_frame="Separated pieces, zero yaw, upright",
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
                  phases=PHASE, joints=joint_names, stroke_budget=LIMIT,
                  state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
                  actions='Pusher XY start, XY end (world metres), duration (seconds)',
                  depth='Camera-axis distance in metres, T maps camera to world',
                  impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    _save(args.out/'manifest.json', report)
