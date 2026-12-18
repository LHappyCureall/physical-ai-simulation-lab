"""Drive a 120 Hz physical scene. Stop time while RTX samples each fourth tick."""
import importlib
import json
import math
import numpy as np
import omni.usd
from PIL import Image
from isaacsim.core.api import World
from isaacsim.sensors.experimental.rtx import CameraSensor
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics

from .parts import box

HZ, FPS = 120, 30
W, H = 1280, 720


def setup(stage):
    prim = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    cfg = PhysxSchema.PhysxSceneAPI.Apply(prim)
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateSolverTypeAttr("TGS")
    cfg.CreateBounceThresholdAttr(.05)
    # Separate the studio backdrop from the finite contact patch. A very wide
    # thin collider led to intermittent cylinder penetrations on the slide.
    box(stage, "/World/Ground", (0., 0., -.035), (100., 100., .07), (.51, .48, .42))
    slab = box(stage, "/World/Support", (0., 0., -.12), (4.4, 1.6, .24), (.5, .5, .5), True)
    slab.MakeInvisible()
    UsdLux.DomeLight.Define(stage, "/World/Studio").CreateIntensityAttr(545.)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr(1470.)
    sun.CreateAngleAttr(10.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(27, -31, -15))


def lens(stage, eye, target):
    g = UsdGeom.Camera.Define(stage, "/World/Camera")
    g.CreateHorizontalApertureAttr(20.)
    g.CreateVerticalApertureAttr(20.*H/W)
    g.CreateFocalLengthAttr(10./math.tan(math.radians(24)))
    g.CreateClippingRangeAttr((.004, 70.))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    g.MakeMatrixXform().Set(view.GetInverse())


def run(name, out, passes):
    world = World(stage_units_in_meters=1., physics_dt=1/HZ, rendering_dt=1/FPS,
                  device="cpu", backend="numpy")
    stage = omni.usd.get_context().get_stage()
    setup(stage)
    if name == "bay":
        from .bay import run_bay
        run_bay(world, stage, out)
        return
    if name == "catalog":
        from . import drop
        print(drop.run(world, stage, out))
        return

    module = importlib.import_module(f"asset_lab.{name}")
    scene = module.build(stage)
    lens(stage, module.EYE, module.TARGET)
    from .snapshot import save
    save(stage, out)
    world.reset()
    if hasattr(scene, "start"):
        scene.start()
    camera = CameraSensor("/World/Camera", resolution=(H, W), annotators=["rgb"])
    for _ in range(18):
        world.render()
    rows = []
    frames = out/"frames"
    frames.mkdir()
    for tick in range(4*HZ+1):
        if tick:
            scene.before(tick/HZ, 1/HZ)
            world.step(render=False)
            if hasattr(scene, "after"):
                scene.after(tick/HZ, 1/HZ)
        if tick % (HZ//FPS):
            continue
        rows.append(scene.sample())
        for _ in range(passes):
            world.render()
        im = camera.get_data("rgb")[0].numpy()[:, :, :3].copy()
        if im.shape != (H, W, 3) or im.std() < 1:
            raise RuntimeError("Invalid camera frame")
        Image.fromarray(im).save(frames/f"{len(rows)-1:04d}.jpg", quality=96, subsampling=0)
        if tick % HZ == 0:
            print(name, tick, rows[-1], flush=True)
    arrays = {k: np.asarray([float(row[k]) for row in rows]) for k in rows[0]}
    raw = dict(asset=name, physics_hz=HZ, fps=FPS, render_passes=passes, resolution=[W, H],
               time=(np.arange(len(rows))/FPS).tolist(), samples={k: v.tolist() for k, v in arrays.items()})
    path = out / "trace.json"
    path.write_text(json.dumps(raw, allow_nan=False))
    raw["metrics"] = module.validate(arrays)
    path.write_text(json.dumps(raw, allow_nan=False, indent=2)+"\n")
    print(raw["metrics"])
