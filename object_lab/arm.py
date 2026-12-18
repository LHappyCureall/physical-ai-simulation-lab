"""V17/V18 hidden properties and closed-loop decisions in a live Isaac Sim scene. Import after SimulationApp startup."""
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
from pose_lab.arm import FPS, LIMIT, PARK, PHASE, Trace, _save, studio
from pose_lab.geometry import FLOOR, HEIGHT, _material
from unified_lab.arm import ScanBench
from .geometry import body
from .planner import load_models, plan
from .protocol import arm_layout, robot


def scene(stage, initial, layout, props):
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
        body(stage, f'/World/Body_{i}', i, pose[:3], pose[3:], layout[i], *props[i], visual=True)
    return base, hand


class PropertyBench(ScanBench):
    """A shared canonical scan plus a fresh mass and inertia assignment for every trial."""

    def __init__(self, out, renders, initial, layout, props, record):
        self.out, self.renders = out, renders
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60,
                           device='cpu', backend='numpy')
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        base, hand = scene(stage, initial, layout, props)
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
        self.nominal_mass = self.bodies.get_masses().copy()
        self.nominal_inertia = self.bodies.get_inertias().copy()
        self.friction = props[:, 1].copy()
        np.testing.assert_allclose(self.nominal_mass.ravel()[self.order_bodies], props[:, 0], rtol=1.e-5)
        if np.any(self.nominal_mass <= 0) or self.nominal_inertia.shape[0] != 3:
            raise ValueError('Invalid nominal rigid body properties')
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

    def configure(self, initial, goal, props):
        """Only set properties at reset. Scale each original inertia by its mass ratio."""
        np.testing.assert_allclose(props[:, 1], self.friction, rtol=0., atol=1.e-7)
        masses = props[self.ids, 0].astype(np.float32).reshape(self.nominal_mass.shape)
        factor = (masses/self.nominal_mass).reshape((3,)+(1,)*(self.nominal_inertia.ndim-1))
        inertias = np.ascontiguousarray(self.nominal_inertia*factor, dtype=np.float32)
        indices = np.arange(3, dtype=np.uint32)
        self.bodies.set_masses(np.ascontiguousarray(masses), indices)
        self.bodies.set_inertias(inertias, indices)
        self.reset(initial, goal)
        measured_m = self.bodies.get_masses().copy()
        measured_i = self.bodies.get_inertias().copy()
        np.testing.assert_allclose(measured_m, masses, rtol=1.e-5)
        np.testing.assert_allclose(measured_i, inertias, rtol=1.e-4, atol=1.e-9)
        return dict(masses_kg=measured_m.ravel()[self.order_bodies].tolist(),
                    inertias_kg_m2=measured_i[self.order_bodies].tolist(),
                    friction=self.friction.tolist())


def episode(bench, out, split, case, mode, initial, goal, props, models):
    name = f'{mode}-{case:03d}'
    measured = bench.configure(initial, goal, props)
    trace = Trace(bench, bench.side is not None and mode == 'risk' and case == 0)
    observed = trace.measure()
    if case == 0:
        Image.fromarray(trace.frames['rgb'][0]).save(out/f'{name}-initial.png')
    logs, planner_ticks, history, status = [], [], [], 'budget'
    for k in range(LIMIT):
        if not np.isfinite(observed).all():
            status = 'lost pose'
            break
        decision = plan(observed.copy(), goal.copy(), LIMIT-k, models, bench.inferred, mode, list(history))
        logs.append(decision)
        start = trace.frames['ticks'][-1]
        planner_ticks.append(start)
        if not decision['commands']:
            status = 'planner stop'
            break
        cmd = np.asarray(decision['commands'][0], dtype=float)
        trace.stroke(cmd)
        after = trace.measure()
        # A single scalar per stroke is exposed. Neither contact labels nor simulator states
        # are supplied to the planner.
        impulse = float(np.sum(trace.frames['paddle'][start:], dtype=np.float64))
        history.append((observed.copy(), cmd.copy(), after.copy(), impulse))
        observed = after
    z = trace.save(out/f'{name}.npz', initial, goal)
    result = dict(split=split, mode=mode, case=case, status=status, planner_ticks=planner_ticks,
                  plans=logs, actions=z['actions'].tolist(), ticks=z['ticks'].tolist(),
                  hand_impulse_Ns=[row[3] for row in history], properties=measured,
                  paddle_Ns=z['paddle'].sum(0).tolist(), contact_Ns=z['contact'].sum(0).tolist())
    _save(out/f'{name}.json', result)
    distance = np.linalg.norm(z['state'][-1, 0, :2]-goal)
    print(f"[Panda] {name} {status} | {len(z['actions'])} strokes | "
          f"{z['paddle'].sum():.4f} Ns | {distance*1000:.2f} mm", flush=True)
    return name


def run(args):
    selected = list(robot(args.split))[:args.count]
    if not selected:
        raise ValueError('Empty set of Panda layouts')
    models = load_models(args.model)
    initial_scan = np.zeros((3, 7))
    initial_scan[:, 0] = [.385, .52, .655]
    initial_scan[:, 2] = FLOOR+HEIGHT/2+.0001
    initial_scan[:, 6] = 1.
    bench = PropertyBench(args.out, args.renders, initial_scan, arm_layout(args.split),
                          np.asarray(selected[0][2]), args.studio)
    scan_sha = bench.calibrate(initial_scan)
    recordings = []
    for i, (initial, goal, props) in enumerate(selected):
        for mode in args.modes:
            recordings.append(episode(bench, args.out, args.split, i, mode, np.asarray(initial),
                                      np.asarray(goal), np.asarray(props), models))
    report = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                  split=args.split, modes=args.modes, recordings=recordings,
                  scan_sha256=scan_sha, scan_frame="Separated pieces, zero yaw, upright",
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
                  base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
                  feedback='After each stroke, RGB-D poses and a scalar hand impulse summed over the stroke',
                  hz=HZ, renders=args.renders, studio_fps=FPS if args.studio else None,
                  phases=PHASE, joints=joint_names, stroke_budget=LIMIT,
                  state='World XYZ, XYZW quaternion, linear XYZ m/s and angular XYZ rad/s',
                  actions='Pusher XY start, XY end (world metres), duration (seconds)',
                  depth='Camera-axis distance in metres, T maps camera to world',
                  impulses='Magnitudes of pair and hand normal impulses (N s), t advances state t to t+1')
    _save(args.out/'manifest.json', report)
