"""Free drops of the saved USDA assets and a loose payload. Audit without Kit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .catalog import generate


KINDS = ("crate", "worktable", "shelving")
NAMES = KINDS + ("payload",)
HZ, STEPS = 120, 360
RADIUS, BALL_MASS = .020, .042
START = np.array([[-1.25, 0., .05], [0., 0., .05], [1.35, 0., .05],
                  [-1.25, 0., .60]])


def _exports():
    for kind in KINDS:
        body = generate(kind)
        yield kind+".usda", body.usda()
        yield kind+".urdf", body.urdf()


def run(world, stage, out):
    """Author the trial, reset the supplied 120 Hz World and record PhysX tensors."""
    import omni.physics.tensors as tensors
    import omni.usd
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P, UsdShade

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for filename, text in _exports():
        (out / filename).write_text(text, encoding="utf-8", newline="\n")
    material = UsdShade.Material.Define(stage, "/World/DropMaterial")
    properties = P.MaterialAPI.Apply(material.GetPrim())
    properties.CreateStaticFrictionAttr(.65)
    properties.CreateDynamicFrictionAttr(.48)
    properties.CreateRestitutionAttr(.08)

    paths = ["/World/Drop_"+name for name in NAMES]
    for i, name in enumerate(NAMES):
        if name == "payload":
            obj = UsdGeom.Sphere.Define(stage, paths[i])
            obj.CreateRadiusAttr(RADIUS)
            root = obj.GetPrim()
            P.CollisionAPI.Apply(root)
            P.RigidBodyAPI.Apply(root)
            P.MassAPI.Apply(root).CreateMassAttr(BALL_MASS)
            colliders = [root]
        else:
            obj = UsdGeom.Xform.Define(stage, paths[i])
            root = obj.GetPrim()
            file = (out / (name+".usda")).resolve().as_posix()
            root.GetReferences().AddReference(file)
            colliders = [p for p in root.GetChildren() if p.HasAPI(P.CollisionAPI)]
            if not root.HasAPI(P.RigidBodyAPI) or len(colliders) != len(generate(name).boxes):
                raise RuntimeError(f"Failed to compose the generated USDA for {name}")
        obj.AddTranslateOp().Set(Gf.Vec3d(*map(float, START[i])))
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
        body.CreateSolverPositionIterationCountAttr(16)
        body.CreateSolverVelocityIterationCountAttr(4)
        for prim in colliders:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            contact.CreateRestOffsetAttr(0.)
            contact.CreateContactOffsetAttr(.001)

    world.reset()
    ctx = omni.usd.get_context()
    sim = tensors.create_simulation_view("numpy", stage_id=ctx.get_stage_id(), backend="physx")
    sim.set_subspace_roots("/")
    bodies = sim.create_rigid_body_view("/World/Drop_*")
    if sorted(bodies.prim_paths) != sorted(paths):
        raise RuntimeError(f"Unexpected rigid bodies {bodies.prim_paths}")
    order = [list(bodies.prim_paths).index(p) for p in paths]
    mass = bodies.get_masses().ravel()[order]
    pose = np.empty((STEPS+1, 4, 7), np.float32)
    velocity = np.empty((STEPS+1, 4, 6), np.float32)
    for k in range(STEPS+1):
        if k:
            world.step(render=False)
        pose[k] = bodies.get_transforms()[order]
        velocity[k] = bodies.get_velocities()[order]
    np.savez_compressed(out / "trace.npz", name=np.array(NAMES), time=np.arange(STEPS+1)/HZ,
                        mass=mass, pose=pose, velocity=velocity)
    report = measure(out)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                      encoding="utf-8", newline="\n")
    return report


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _local(offset, quat):
    """Rotate world-space offsets into body coordinates. Quaternions are xyzw."""
    v, w = quat[:, :3], quat[:, 3:4]
    return offset + 2*np.cross(v, np.cross(v, offset) - w*offset)


def measure(out):
    """Verify the source assets and recompute all metrics from a saved run."""
    out = Path(out)
    for filename, text in _exports():
        _require((out/filename).read_text(encoding="utf-8") == text, f"{filename} differs from template")
    with np.load(out / "trace.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["name"], NAMES)
        np.testing.assert_allclose(data["time"], np.arange(STEPS+1)/HZ, rtol=0, atol=1e-9)
        mass = data["mass"]
        expected = [generate(k).mass for k in KINDS] + [BALL_MASS]
        np.testing.assert_allclose(mass, expected, rtol=1e-5)
        pose, vel = data["pose"].astype(float), data["velocity"].astype(float)
    for a, size in [(pose, 7), (vel, 6)]:
        _require(a.shape == (STEPS+1, 4, size) and np.isfinite(a).all(), "Invalid tensor trace")
    np.testing.assert_allclose(pose[0, :, :3], START, rtol=0, atol=.004)
    np.testing.assert_allclose(np.linalg.norm(pose[:, :, 3:], axis=-1), 1., atol=1e-4)

    # Use the actual moving crate frame, including any translation or tilt.
    crate = generate("crate")
    base = next(b for b in crate.boxes if b.name == "floor")
    support = base.center[2] + base.size[2]/2
    local = _local(pose[:, 3, :3]-pose[:, 0, :3], pose[:, 0, 3:])
    clearance = pose[:, :, 2].copy()
    clearance[:, 3] = local[:, 2] - support - RADIUS
    tail = slice(-HZ//2, None)
    report = {"hz": HZ, "steps": STEPS, "settle_samples": HZ//2,
              "trace_sha256": hashlib.sha256((out/"trace.npz").read_bytes()).hexdigest()}
    for i, name in enumerate(NAMES):
        gap = clearance[:, i]
        speed = np.linalg.norm(vel[tail, i, :3], axis=1)
        angular = np.linalg.norm(vel[tail, i, 3:], axis=1)
        # Start rebound measurement when the descent first slows at the support.
        incoming = int(np.argmin(vel[:, i, 2]))
        _require(0 < incoming < STEPS and vel[incoming, i, 2] < -.6 and abs(gap[incoming]) < .04,
                 f"{name} did not fall freely onto its support")
        peak = float(np.max(gap[incoming+1:]))
        err = float(np.max(np.abs(gap[tail])))
        _require(gap.min() > -.025 and peak < .035, f"{name} penetration or excess bounce")
        _require(err < .003 and speed.max() < .015, f"{name} failed to settle")
        result = {"mass_kg": float(mass[i]), "peak_descent_m_s": float(-vel[incoming, i, 2]),
                  "peak_gap_after_descent_mm": peak*1000, "tail_max_error_mm": err*1000,
                  "tail_max_speed_m_s": float(speed.max()), "tail_max_spin_rad_s": float(angular.max()),
                  "final_xyz_m": pose[-1, i, :3].tolist()}
        if name == "payload":
            # Check the ball clears even the two inset rails during entry.
            below = local[:, 2] - RADIUS < crate.height
            _require(below.any(), "Ball did not enter crate")
            half = np.array([crate.width/2-support, crate.depth/2-2*support])
            margin = np.min(half - np.abs(local[below, :2]) - RADIUS)
            _require(local[0, 2] > crate.height+RADIUS and margin > 0, "Ball missed crate interior")
            result.update(interior_margin_mm=float(margin*1000),
                          center_above_crate_base_mm=float(local[-1, 2]*1000),
                          expected_center_mm=(support+RADIUS)*1000)
        else:
            drift = np.linalg.norm(pose[tail, i, :2]-START[i, :2], axis=1)
            tilt = np.degrees(2*np.arcsin(np.clip(np.linalg.norm(pose[tail, i, 3:5], axis=1), 0, 1)))
            _require(drift.max() < .02 and tilt.max() < 1. and angular.max() < .05,
                     f"{name} fell over or slid away")
            result.update(tail_max_drift_mm=float(drift.max()*1000), tail_max_tilt_deg=float(tilt.max()))
        report[name] = result
    return report


def audit(out):
    report = measure(out)
    stored = json.loads((Path(out)/"metrics.json").read_text(encoding="utf-8"))
    _require(report.keys() == stored.keys(), "Unexpected catalog fields")
    for key, value in report.items():
        if key in NAMES:
            _require(value.keys() == stored[key].keys(), f"Unexpected results for {key}")
            for metric, number in value.items():
                np.testing.assert_allclose(number, stored[key][metric], rtol=1e-9, atol=1e-10,
                                           err_msg=f"{key}.{metric}")
        else:
            _require(value == stored[key], f"Mismatch in {key}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
