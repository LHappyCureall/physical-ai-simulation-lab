"""Franka test bench. Import only inside an initialized Isaac Sim application."""
import os
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import omni.usd
import omni.physics.tensors as tensors
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics as P, UsdShade

from .franka_ik import ik, qhome, joint_names, vel
from .vision import locate

HZ = 240
DT = 1 / HZ
TIP = .155
HOME = np.array([.305, 0., .111])
W, H = 640, 360
EYE = [.62, 0., .92]
K = np.array([[W, 0., (W-1)/2], [0., W, (H-1)/2], [0., 0., 1.]])
T = np.diag([1., -1., -1., 1.])
T[:3, 3] = EYE


def panda_asset():
    if "PANDA_USD" in os.environ:
        return Path(os.environ["PANDA_USD"]).resolve()
    local = Path(__file__).resolve().parents[1] / "runs/panda/panda_arm_hand/panda_arm_hand.usda"
    if local.is_file():
        return local
    return Path(os.environ["ISAAC_PATH"]) / "assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"


def build(stage):
    asset = panda_asset()
    if not asset.is_file():
        raise FileNotFoundError("Set PANDA_USD to a converted Panda arm and hand USD")
    franka = UsdGeom.Xform.Define(stage, "/World/Franka").GetPrim()
    franka.GetReferences().AddReference(asset.as_posix())
    parts = {p.GetName():p for p in Usd.PrimRange(franka)}
    for p in Usd.PrimRange(franka):
        if p.HasAPI(P.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
    art = PhysxSchema.PhysxArticulationAPI.Apply(parts["panda_link0"])
    art.CreateEnabledSelfCollisionsAttr(False)
    art.CreateSolverPositionIterationCountAttr(32)
    art.CreateSolverVelocityIterationCountAttr(8)
    for i, name in enumerate(joint_names):
        angular = i < 7
        d = P.DriveAPI.Apply(parts[name], "angular" if angular else "linear")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(float(np.deg2rad(2200 if i < 4 else 900)) if angular else 1300.)
        d.CreateDampingAttr(float(np.deg2rad(100 if i < 4 else 35)) if angular else 18.)
        d.CreateMaxForceAttr([87,87,87,87,12,12,12,40,40][i])

    def box(path, pos, size, color, friction=None):
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.)
        g.AddTranslateOp().Set(Gf.Vec3d(*pos))
        g.AddScaleOp().Set(Gf.Vec3f(*size))
        prim = g.GetPrim()
        mat = UsdShade.Material.Define(stage, "/World/Looks/" + prim.GetName())
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Paint"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.65)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        binding.Bind(mat)
        if friction is not None:
            P.CollisionAPI.Apply(prim)
            cfg = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            cfg.CreateRestOffsetAttr(0.)
            cfg.CreateContactOffsetAttr(.0005)
            physics = P.MaterialAPI.Apply(mat.GetPrim())
            physics.CreateStaticFrictionAttr(friction)
            physics.CreateDynamicFrictionAttr(friction)
            physics.CreateRestitutionAttr(0.)
            binding.Bind(mat, materialPurpose="physics")
        return prim

    # Friction on a pair is the average. Set the table to zero and slider to twice mu.
    hand = str(parts["panda_hand"].GetPath())
    box(hand+"/Pusher", (0,0,TIP), (.024,.052,.014), (.01,.17,.75), 0.)
    box(hand+"/Handle", (0,0,.117), (.018,.018,.076), (.03,.15,.36))
    box("/World/Table", (.665,0,.08), (1.,.58,.04), (.085,.19,.22), 0.)
    block = box("/World/Block", (.465,.018,.1101), (.10,.08,.02), (1.,.72,.015), .4)
    P.RigidBodyAPI.Apply(block)
    P.MassAPI.Apply(block).CreateMassAttr(.25)
    cfg = PhysxSchema.PhysxRigidBodyAPI.Apply(block)
    cfg.CreateSleepThresholdAttr(0.)
    cfg.CreateSolverPositionIterationCountAttr(16)
    cfg.CreateSolverVelocityIterationCountAttr(4)
    cfg.CreateLinearDampingAttr(0.)
    cfg.CreateAngularDampingAttr(0.)
    PhysxSchema.PhysxContactReportAPI.Apply(block).CreateThresholdAttr(0.)
    UsdLux.DomeLight.Define(stage, "/World/Studio").CreateIntensityAttr(680.)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr(1150.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-18,30,0))
    cam = UsdGeom.Camera.Define(stage, "/World/Top")
    cam.CreateHorizontalApertureAttr(20.)
    cam.CreateVerticalApertureAttr(20.*H/W)
    cam.CreateFocalLengthAttr(20.)
    cam.CreateClippingRangeAttr((.01, 5.))
    cam.AddTranslateOp().Set(Gf.Vec3d(*EYE))
    return str(parts["panda_link0"].GetPath()), hand


class Bench:
    def __init__(self, out, renders=5):
        self.out = out
        self.renders = renders
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=1/60,
                           device="cpu", backend="numpy")
        ctx = omni.usd.get_context()
        base, hand = build(ctx.get_stage())
        self.world.reset()
        self.sim = tensors.create_simulation_view("numpy", stage_id=ctx.get_stage_id(), backend="physx")
        self.sim.set_subspace_roots("/")
        self.arm = self.sim.create_articulation_view(base)
        self.block = self.sim.create_rigid_body_view("/World/Block")
        self.pair = self.sim.create_rigid_contact_view("/World/Block", [hand])
        if not (self.arm.count == self.block.count == self.pair.sensor_count == self.pair.filter_count == 1):
            raise RuntimeError("Expected one Panda, one slider and their specific contact pair")
        self.hand = list(self.arm.shared_metatype.link_names).index("panda_hand")
        self.order = [list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.idx = np.array([0], np.uint32)
        self.cmd = self.arm.get_dof_positions().copy()
        self.home_q = qhome.copy()
        for _ in range(8):
            self.home_q = ik(self.home_q, HOME, 0., TIP)
        self.home_q[7:] = .012
        self.inertia = self.block.get_inertias().copy()
        self.reset(.465,.018,.25,.2)
        self.camera = CameraSensor("/World/Top", resolution=(H,W),
                                   annotators=["rgb", "distance_to_image_plane"])
        for _ in range(16):
            self.world.render()
        print("BENCH READY", self.tcp(), self.truth(), flush=True)

    def reset(self, x, y, mass, mu):
        # The only direct writes to simulation state, at episode initialization.
        self.q = self.home_q.copy()
        self.cmd[0,self.order] = self.q
        self.arm.set_dof_positions(self.cmd,self.idx)
        self.arm.set_dof_velocities(np.zeros_like(self.cmd),self.idx)
        self.arm.set_dof_position_targets(self.cmd,self.idx)
        self.block.set_transforms(np.array([[x,y,.1101,0,0,0,1]],np.float32),self.idx)
        self.block.set_velocities(np.zeros((1,6),np.float32),self.idx)
        self.block.set_masses(np.array([[mass]],np.float32),self.idx)
        self.block.set_inertias(self.inertia*(mass/.25), self.idx)
        self.block.set_material_properties(np.array([[[2*mu,2*mu,0]]],np.float32),self.idx)
        np.testing.assert_allclose(self.block.get_masses().ravel(), [mass], rtol=1e-5)
        np.testing.assert_allclose(self.block.get_material_properties().ravel(), [2*mu,2*mu,0], atol=1e-6)
        for _ in range(60):
            self.world.step(render=False)

    def truth(self):
        return self.block.get_transforms()[0].copy()

    def tcp(self):
        pose = self.arm.get_link_transforms()[0,self.hand]
        return pose[:3] + Rotation.from_quat(pose[3:]).as_matrix()[:,2]*TIP

    def step(self, target):
        ref = ik(self.q,np.asarray(target),0.,TIP)
        self.q += np.clip(ref-self.q,-vel*DT*.95,vel*DT*.95)
        self.q[7:] = .012
        self.cmd[0,self.order] = self.q
        self.arm.set_dof_position_targets(self.cmd,self.idx)
        self.world.step(render=False)
        return self.pair.get_contact_force_matrix(DT).reshape(-1,3).sum(0).copy()

    def observe(self, renders=None):
        for _ in range(renders or self.renders):
            self.world.render()
        rgb = self.camera.get_data("rgb")[0].numpy()[:,:,:3].copy()
        depth = self.camera.get_data("distance_to_image_plane")[0].numpy().reshape(H,W).copy()
        return locate(rgb,depth,K,T), rgb, depth

    def smoke(self):
        obs,rgb,depth = self.observe(6)
        Image.fromarray(rgb).save(self.out/"initial.png")
        np.savez_compressed(self.out/"camera.npz", depth=depth, rgb=rgb, K=K, T=T)
        print("OBS",obs, rgb.shape, np.nanpercentile(depth,[5,50,95]),flush=True)
        if obs is None:
            raise RuntimeError("Initial RGB-D not localized")
        from .franka_trials import trial
        trial(self, self.out, (.465,.018,.25,.2), .50)
