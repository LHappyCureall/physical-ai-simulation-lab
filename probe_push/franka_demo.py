"""Record one Franka demo for tools/franka_video.py inside a running Kit app.

The side and overhead RGB images come from the same paused physics step.
The CSV reports RGB-D detections and the peak hand/slider force magnitude
since the preceding saved frame. A phase event can share a simulation time
with another frame. Its frame number remains unique and its force is blank
if no physics step has elapsed.
"""
import csv
from pathlib import Path

import numpy as np
import omni.usd
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade

from .franka_scene import HZ


def _studio(stage):
    """Add strictly visual geometry. Coordinates match the tabletop at z=0.1 m."""
    root = "/World/Demo"
    UsdGeom.Xform.Define(stage, root)
    materials = {}
    for name, color in {
        "Slate": (.056, .079, .115),
        "Base": (.018, .034, .052),
        "Steel": (.24, .31, .39),
        "Ink": (.63, .79, .86),
        "Target": (.99, .075, .18),
    }.items():
        mat = UsdShade.Material.Define(stage, root + "/Looks/" + name)
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Paint"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.75)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = mat

    def box(name, position, size, paint):
        prim = UsdGeom.Cube.Define(stage, root + "/" + name)
        prim.CreateSizeAttr(1.)
        prim.AddTranslateOp().Set(Gf.Vec3d(*position))
        prim.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(materials[paint])

    box("Floor", (0, 0, -.06), (64., 64., .04), "Slate")
    box("Mount", (0, 0, -.025), (.28, .29, .03), "Base")
    box("Plate", (0, 0, -.005), (.265, .275, .01), "Steel")
    box("Stand", (.665, 0, .002), (.94, .52, .084), "Base")
    box("Rim", (.665, 0, .052), (.99, .57, .016), "Steel")

    # Stow the goal marker below the floor until the first RGB-D detection.
    goal = UsdGeom.Xform.Define(stage, root + "/Goal").AddTranslateOp()
    goal.Set(Gf.Vec3d(0, 0, -1))
    for edge, sign in (("Near", -1), ("Far", 1)):
        # The 50 mm scale is outside the slider's path in both views.
        for i in range(19):
            length = .021 if i % 2 == 0 else .011
            box(f"{edge}{i}", (.20 + .05*i, sign*(.21-length/2), .1001),
                (.002, length, .0002), "Ink")
        box("Goal/" + edge, (0, sign*.153, .1002), (.007, .068, .0004), "Target")
        box("Goal/" + edge + "Cap", (0, sign*.119, .1002), (.036, .006, .0004), "Target")
    for i in range(9):
        box(f"Goal/Dash{i}", (0, (i-4)*.025, .1002), (.004, .013, .0004), "Target")

    camera = UsdGeom.Camera.Define(stage, root + "/Side")
    camera.CreateHorizontalApertureAttr(20.)
    camera.CreateVerticalApertureAttr(20.*540/960)
    camera.CreateFocalLengthAttr(19.6)
    camera.CreateClippingRangeAttr((.01, 40.))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.85, -1.54, .88),
                                   Gf.Vec3d(.44, 0, .35), Gf.Vec3d(0, 0, 1))
    camera.MakeMatrixXform().Set(view.GetInverse())
    return goal, CameraSensor(root + "/Side", resolution=(540, 960), annotators=["rgb"])


class DemoRecorder:
    def __init__(self, bench, out):
        self.bench = bench
        self.out = Path(out)
        for directory in ("frames", "overhead"):
            (self.out / directory).mkdir(parents=True, exist_ok=True)
        self.target = self.fit = self._shown_target = None
        self.steps = 0
        self.peak = None
        self.rows = []
        self.goal, self.side = _studio(omni.usd.get_context().get_stage())
        for _ in range(16):
            bench.world.render()

    def sample(self, phase, force=None, initial=False):
        """Call once per physics step or with initial=True for a phase event."""
        if not initial:
            self.steps += 1
            if force is not None:
                self.peak = max(self.peak or 0., float(np.linalg.norm(force)))
            if self.steps % (HZ // 30):
                return

        if self.target != self._shown_target:
            position = (0., 0., -1.) if self.target is None else (float(self.target), 0., 0.)
            self.goal.Set(Gf.Vec3d(*position))
            self._shown_target = self.target
        observation, overhead, _ = self.bench.observe()
        side = self.side.get_data("rgb")[0].numpy()[:, :, :3].copy()
        frame = len(self.rows)
        for directory, rgb in (("frames", side), ("overhead", overhead)):
            Image.fromarray(rgb).save(self.out / directory / f"{frame:05d}.jpg",
                                      quality=95, subsampling=0)
        obs = observation or {}
        fit = self.fit or {}
        self.rows.append((frame, phase, obs.get("x"), obs.get("y"), self.target,
                          fit.get("mass_kg"), fit.get("mu"), self.peak, self.steps / HZ))
        self.peak = None

    def close(self):
        with (self.out / "frames.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("frame", "phase", "x_m", "y_m", "target_m",
                             "estimate_kg", "estimate_mu", "contact_N", "time_s"))
            writer.writerows(self.rows)
