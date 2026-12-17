"""One camera-aimed Panda stroke followed by free motion in the visual arena.

Import inside Isaac Sim. Only drive targets change after initialization. The
overhead camera and optional studio camera sample the same paused physics tick.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import omni.physics.tensors as tensors
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics as P, UsdShade

from probe_push.franka_ik import ik, joint_names, qhome
from probe_push.franka_scene import Bench, DT, H, HOME, K, T, TIP, W, build
from probe_push.franka_trials import glide
from .spec import COLORS, FPS, HZ, LIMIT, MATERIALS, SHAPES
from .vision import locate


CENTER = np.array([.62, 0.])
XY = np.array([[.467, -.004], [.569, .004], [.650, -.003], [.735, .003]])
MATERIAL_IDS = [1, 0, 2, 1]
ATTRS = np.column_stack((SHAPES, MATERIALS[MATERIAL_IDS]))
SPEED, SPAN = .70, .078
LIFT = .070
STRIDE = HZ // FPS
STROKE_STEPS = round(HZ * np.pi * SPAN / (2*SPEED))


def _surface(stage, geometry, color, friction=None, restitution=None):
    prim = geometry.GetPrim()
    mat = UsdShade.Material.Define(stage, "/World/Looks/Launch_" + prim.GetName())
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Paint"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.75)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(mat)
    if friction is not None:
        P.CollisionAPI.Apply(prim)
        contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        contact.CreateRestOffsetAttr(0.)
        contact.CreateContactOffsetAttr(.0005)
        props = P.MaterialAPI.Apply(mat.GetPrim())
        props.CreateStaticFrictionAttr(float(friction))
        props.CreateDynamicFrictionAttr(float(friction))
        props.CreateRestitutionAttr(float(restitution))
        mix = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        mix.CreateFrictionCombineModeAttr("average")
        mix.CreateRestitutionCombineModeAttr("average")
        binding.Bind(mat, materialPurpose="physics")
    return prim


def _box(stage, name, position, size):
    g = UsdGeom.Cube.Define(stage, "/World/" + name)
    g.CreateSizeAttr(1.)
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    g.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    return g


def _arena(stage):
    base, hand = build(stage)
    stage.RemovePrim("/World/Block")
    stage.RemovePrim("/World/Table")
    scene = next(p for p in stage.Traverse() if p.IsA(P.Scene))
    cfg = PhysxSchema.PhysxSceneAPI.Apply(scene)
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateSolverTypeAttr("TGS")
    cfg.CreateEnableStabilizationAttr(False)
    cfg.CreateBounceThresholdAttr(.03)
    # The table is purely visual. Z and roll/pitch locks enforce planar motion.
    table = _box(stage, "Table", (.665, 0, .08), (1., .58, .04))
    _surface(stage, table, (.065, .095, .12))
    x, y = LIMIT
    for i, (dx, dy, sx, sy) in enumerate([
        (-x-.008, 0., .016, 2*y+.032), (x+.008, 0., .016, 2*y+.032),
        (0., -y-.008, 2*x, .016), (0., y+.008, 2*x, .016),
    ]):
        wall = _box(stage, f"Rail_{i}", (CENTER[0]+dx, CENTER[1]+dy, .11), (sx, sy, .02))
        _surface(stage, wall, (.25, .32, .38), .1, .8)

    for i, (kind, hx, hy, mass, mu, restitution) in enumerate(ATTRS):
        pos = (float(XY[i, 0]), float(XY[i, 1]), .11)
        if kind:
            geometry = _box(stage, f"Body_{i}", pos, (2*hx, 2*hy, .02))
        else:
            geometry = UsdGeom.Cylinder.Define(stage, f"/World/Body_{i}")
            geometry.CreateAxisAttr(UsdGeom.Tokens.z)
            geometry.CreateHeightAttr(.02)
            geometry.CreateRadiusAttr(float(hx))
            geometry.AddTranslateOp().Set(Gf.Vec3d(*pos))
        prim = _surface(stage, geometry, COLORS[i], mu, restitution)
        P.RigidBodyAPI.Apply(prim)
        P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateDisableGravityAttr(True)
        body.CreateLockedPosAxisAttr(4)
        body.CreateLockedRotAxisAttr(3)
        body.CreateSleepThresholdAttr(0.)
        body.CreateLinearDampingAttr(.08)
        body.CreateAngularDampingAttr(.08)
        body.CreateSolverPositionIterationCountAttr(16)
        body.CreateSolverVelocityIterationCountAttr(4)
    return base, hand


class LaunchBench(Bench):
    """Reuse the Panda TCP, joint drives and rate-limited IK in Bench.step."""

    def __init__(self, out, renders, studio):
        self.out, self.renders = out, renders
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60,
                           device="cpu", backend="numpy")
        ctx = omni.usd.get_context()
        base, hand = _arena(ctx.get_stage())
        self.world.reset()
        self.sim = tensors.create_simulation_view("numpy", stage_id=ctx.get_stage_id(), backend="physx")
        self.sim.set_subspace_roots("/")
        self.arm = self.sim.create_articulation_view(base)
        self.bodies = self.sim.create_rigid_body_view("/World/Body_*")
        paths = [f"/World/Body_{i}" for i in range(4)]
        self.neighbors = np.array([[j for j in range(4) if j != i] for i in range(4)])
        filters = [[paths[j] for j in row] + [hand] for row in self.neighbors]
        self.pair = self.sim.create_rigid_contact_view(paths, filters)
        if (self.arm.count, self.bodies.count, self.pair.sensor_count, self.pair.filter_count) != (1, 4, 4, 4):
            raise RuntimeError("Expected one arm and four bodies with three neighbors and a hand filter")
        self.sensor = np.array([paths.index(p) for p in self.pair.sensor_paths])
        self.body_order = np.argsort([paths.index(p) for p in self.bodies.prim_paths])
        np.testing.assert_array_equal(np.sort(self.sensor), np.arange(4))
        np.testing.assert_allclose(self.bodies.get_masses().ravel()[self.body_order], ATTRS[:, 3], rtol=1e-5)
        self.hand = list(self.arm.shared_metatype.link_names).index("panda_hand")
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
        self.camera = CameraSensor("/World/Top", resolution=(H, W),
                                   annotators=["rgb", "distance_to_image_plane"])
        self.side = None
        if studio:
            from probe_push.franka_demo import _studio
            (out / "frames").mkdir()
            _, self.side = _studio(ctx.get_stage())
            ctx.get_stage().RemovePrim("/World/Demo/Goal")
        for _ in range(16):
            self.world.render()

    def observe(self, renders=None):
        for _ in range(renders or self.renders):
            self.world.render()
        rgb = self.camera.get_data("rgb")[0].numpy()[:, :, :3].copy()
        depth = self.camera.get_data("distance_to_image_plane")[0].numpy().reshape(H, W).astype(np.float32)
        return locate(rgb, depth, K, T), rgb, depth

    def state(self):
        pose = self.bodies.get_transforms()[self.body_order]
        v = self.bodies.get_velocities()[self.body_order]
        if np.max(np.abs(pose[:, 2:5] - [.11, 0, 0])) > 1e-5:
            raise RuntimeError("Out-of-plane motion")
        z, w = pose[:, 5], pose[:, 6]
        yaw = np.arctan2(2*z*w, w*w-z*z)
        return np.column_stack((pose[:, :2]-CENTER, v[:, :2], yaw, v[:, 5])).astype(np.float32)

    def capture(self, index, samples):
        obs, rgb, depth = self.observe()
        obs[:, :2] -= CENTER
        samples["vision"].append(obs)
        samples["rgb"].append(rgb)
        samples["depth"].append(depth)
        samples["state"].append(self.state())
        samples["q"].append(self.arm.get_dof_positions()[0, self.order].copy())
        samples["tcp"].append(self.tcp())
        if self.side is not None:
            side = self.side.get_data("rgb")[0].numpy()[:, :, :3].copy()
            Image.fromarray(side).save(self.out / "frames" / f"{index:05d}.jpg", quality=95, subsampling=0)


def _target(start, step):
    if step <= STROKE_STEPS:
        return start + [.5 * SPAN * (1 - np.cos(np.pi * step / STROKE_STEPS)), 0, 0]
    # Clear the rails vertically, then move out of the overhead camera's way.
    def ease(u):
        u = min(1., u)
        return u*u*(3-2*u)
    elapsed = (step - STROKE_STEPS)*DT
    raised = start + [SPAN, 0, LIFT]
    if elapsed <= .14:
        return start + [SPAN, 0, LIFT*ease(elapsed/.14)]
    return raised + (HOME + [0., 0., LIFT] - raised)*ease((elapsed-.14)/.40)


def launch(out, renders=5, tail=132, studio=False):
    bench = LaunchBench(out, renders, studio)
    origin, initial_rgb, initial_depth = bench.observe(6)
    Image.fromarray(initial_rgb).save(out / "initial.png")
    print("Camera origins in world frame", origin, flush=True)
    if not np.isfinite(origin[0, :2]).all():
        raise RuntimeError("Cannot aim without a detected yellow rectangle")
    # Only the camera position and calibrated half-widths determine the path.
    x, y = origin[0, :2]
    start = np.array([x - SHAPES[0, 1] - .012 - .048, y, HOME[2]])
    above = start + [0., 0., LIFT]
    glide(bench, bench.tcp(), above, .40, None, "approach")
    glide(bench, bench.tcp(), start, .25, None, "descend")
    print("Ready at", bench.tcp(), "target", start, flush=True)
    samples = {k: [] for k in ("state", "rgb", "depth", "vision", "q", "tcp")}
    bench.capture(0, samples)
    np.testing.assert_allclose(samples["state"][0][:, :2], XY - CENTER, atol=.0002)
    np.testing.assert_allclose(bench.tcp(), start, atol=.003)

    contacts, hand = [], []
    last, frame = None, 0
    while last is None or frame < last + tail:
        if frame > tail + 60 or (last is None and frame >= FPS):
            raise RuntimeError("Paddle contact missing or sustained beyond launch")
        accumulated = np.zeros((4, 4), np.float32)
        for k in range(1, STRIDE + 1):
            bench.step(_target(start, frame*STRIDE + k))
            # A unit dt returns normal impulses. Integrate all eight physics
            # ticks separately so sub-frame impacts cannot disappear.
            impulses = bench.pair.get_normal_contact_force_matrix(1.)
            accumulated[bench.sensor] += np.linalg.norm(impulses, axis=-1)
        matrix = np.zeros((4, 4), np.float32)
        matrix[np.arange(4)[:, None], bench.neighbors] = accumulated[:, :3]
        contacts.append(np.maximum(matrix, matrix.T))
        hand.append(accumulated[:, 3])
        frame += 1
        if hand[-1].sum() > 1e-7:
            last = frame
            print("Paddle impulse into frame", frame, hand[-1], flush=True)
        bench.capture(frame, samples)
        if frame % FPS == 0:
            print("Recorded", frame, "intervals, pair impulses", np.sum(contacts, axis=0), flush=True)

    arrays = {k: np.asarray(v) for k, v in samples.items()}
    hand = np.asarray(hand)
    arrays.update(attrs=ATTRS.astype(np.float32), contact=np.asarray(contacts),
                  paddle=hand.sum(axis=1), paddle_by_body=hand, t=np.arange(frame+1)/FPS,
                  K=K, T=T, aim_rgb=initial_rgb, aim_depth=initial_depth)
    np.savez_compressed(out / "raw.npz", **arrays)
    config = dict(isaac=(Path(os.environ["ISAAC_PATH"]) / "VERSION").read_text().strip(),
                  hz=HZ, fps=FPS, frames=frame+1, renders=renders, studio=studio, tail=tail,
                  last_contact_frame=last, origin_world_xy=[float(x), float(y)],
                  paddle_start_world=start.tolist(), center_world_xy=CENTER.tolist(),
                  material_ids=MATERIAL_IDS, speed_mps=SPEED, stroke_m=SPAN, stroke_ticks=STROKE_STEPS,
                  q_names=joint_names, state=["x", "y", "vx", "vy", "yaw", "omega"],
                  vision=["x", "y", "yaw", "coverage"], attrs=["box", "hx", "hy", "mass", "mu", "e"],
                  contact="Sum of 240 Hz normal impulse magnitudes in each 30 Hz interval, N s",
                  coordinates="state and vision relative to arena center, tcp and camera T in world",
                  paddle_Ns=float(hand.sum()), pair_Ns=arrays["contact"].sum(axis=0).tolist(),
                  visible=np.isfinite(arrays["vision"][..., 0]).sum(axis=0).tolist())
    (out / "launch.json").write_text(json.dumps(config, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Launch complete", config, flush=True)
