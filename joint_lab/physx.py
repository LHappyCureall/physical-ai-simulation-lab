"""Batched V12 panel trials in CPU PhysX. No cameras or render loop."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scene_lab.motion_protocol import HEIGHT, THICKNESS, Z, markers, rotation
from .protocol import HORIZON, HZ, PREFIX, SPLITS, STRIDE, sample


def _stage(specs, offsets):
    """One constrained body per action branch, using the panel collider from V11."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics as P

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    P.SetStageKilogramsPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(HZ)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    scene = P.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    cfg = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateBroadphaseTypeAttr("MBP")
    cfg.CreateSolverTypeAttr("TGS")
    cfg.CreateEnableStabilizationAttr(False)
    cfg.CreateTimeStepsPerSecondAttr(HZ)

    def quat(angle):
        return Gf.Quatf(float(np.cos(angle/2)), 0., 0., float(np.sin(angle/2)))

    for i, (model, origin) in enumerate(zip(specs, offsets)):
        xy = np.asarray(model["center"], dtype=float) + origin
        yaw = float(model["yaw"])
        path = f"/World/Panel_{i}"
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), Z))
        obj.AddOrientOp().Set(quat(yaw))
        body = obj.GetPrim()
        P.RigidBodyAPI.Apply(body)
        P.MassAPI.Apply(body).CreateMassAttr(float(model["mass"]))
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        rb.CreateSolverPositionIterationCountAttr(16)
        rb.CreateSolverVelocityIterationCountAttr(4)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateLinearDampingAttr(float(model["drag"]))
        rb.CreateAngularDampingAttr(float(model["drag"]))
        face = UsdGeom.Cube.Define(stage, path+"/Face")
        face.CreateSizeAttr(1.)
        face.AddScaleOp().Set(Gf.Vec3f(float(model["width"]), THICKNESS, HEIGHT))
        P.CollisionAPI.Apply(face.GetPrim())
        shape = PhysxSchema.PhysxCollisionAPI.Apply(face.GetPrim())
        shape.CreateContactOffsetAttr(.0008)
        shape.CreateRestOffsetAttr(0.)

        if model["kind"] == "slide":
            joint = P.PrismaticJoint.Define(stage, f"/World/Guide_{i}")
            joint.CreateAxisAttr("X")
            angle = np.arctan2(*model["axis"][::-1])
            anchor, local, limit = xy, (0., 0.), .41
        elif model["kind"] == "hinge":
            joint = P.RevoluteJoint.Define(stage, f"/World/Guide_{i}")
            joint.CreateAxisAttr("Z")
            angle = yaw
            anchor = np.asarray(model["pivot"], dtype=float) + origin
            local, limit = rotation(yaw).T @ (anchor-xy), 115.
        else:
            raise ValueError("Unknown guide")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(float(anchor[0]), float(anchor[1]), Z))
        joint.CreateLocalPos1Attr(Gf.Vec3f(float(local[0]), float(local[1]), 0.))
        joint.CreateLocalRot0Attr(quat(angle))
        joint.CreateLocalRot1Attr(quat(angle-yaw))
        joint.CreateLowerLimitAttr(-limit)
        joint.CreateUpperLimitAttr(limit)
    return stage


def _batch(specs, actions):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdUtils

    n, steps, _ = actions.shape
    # All joint limits keep the moving collider inside a 1.5 m square.
    side = int(np.ceil(np.sqrt(n)))
    k = np.arange(n)
    offsets = (1.5*(np.column_stack((k % side, k // side))-(side-1)/2)).astype(np.float32)
    stage = _stage(specs, offsets)
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    sid = key.ToLongInt()
    sim = get_physx_simulation_interface()
    dt = 1./HZ
    poses = np.empty((n, steps+1, 7), np.float32)
    try:
        sim.attach_stage(sid)
        sim.simulate(dt, 0.)  # set up constraints at rest before recording
        sim.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id=sid, backend="physx")
        view.set_subspace_roots("/")
        bodies = view.create_rigid_body_view("/World/Panel_*")
        order = np.array([int(p.rsplit("_", 1)[1]) for p in bodies.prim_paths])
        np.testing.assert_array_equal(np.sort(order), np.arange(n))
        np.testing.assert_allclose(bodies.get_masses().ravel(),
                                   [specs[i]["mass"] for i in order], rtol=1e-5)
        ids = np.arange(n, dtype=np.uint32)
        commands = np.zeros((steps, n, 3), np.float32)
        commands[:, :, :2] = actions[order].transpose(1, 0, 2)
        poses[order, 0] = bodies.get_transforms()
        for frame, command in enumerate(commands):
            for tick in range(STRIDE):
                bodies.apply_forces_and_torques_at_position(command, None, None, ids, True)
                sim.simulate(dt, (1+frame*STRIDE+tick)*dt)
                sim.fetch_results()
            poses[order, frame+1] = bodies.get_transforms()
        del bodies, view
    finally:
        sim.detach_stage()
        cache.Erase(key)
    poses[:, :, :2] -= offsets[:, None]
    # One solver step settles the guide. Bound the post-settle shift to 50 microns
    # and keep that measured rest pose as the first observation.
    np.testing.assert_allclose(poses[:, 0, :2], [s["center"] for s in specs], atol=5e-5)
    if not np.isfinite(poses).all() or np.max(np.abs(poses[:, :, 2]-Z)) > .002:
        raise RuntimeError("Invalid planar trajectory")
    return np.array([markers(p, s["width"]) for p, s in zip(poses, specs)], dtype=np.float32)


def simulate(specs, actions, batch_size=96):
    """Apply [world, branch, step, XY] COM forces and return both XY tags, including rest."""
    actions = np.asarray(actions, dtype=np.float32)
    if (actions.ndim != 4 or actions.shape[3] != 2 or actions.shape[0] != len(specs)
            or min(actions.shape) < 1 or not np.isfinite(actions).all() or batch_size < 1):
        raise ValueError("Expected finite [world, branch, step, 2] forces and a positive batch size")
    n, b, t, _ = actions.shape
    flat = actions.reshape(n*b, t, 2)
    xy = np.empty((n*b, t+1, 2, 2), np.float32)
    for start in range(0, n*b, batch_size):
        stop = min(start+batch_size, n*b)
        xy[start:stop] = _batch([specs[i//b] for i in range(start, stop)], flat[start:stop])
        print(f"[PhysX] {stop}/{n*b} branches", flush=True)
    return xy.reshape(n, b, t+1, 2, 2)


def generate(out, splits, batch_size=96, smoke=False):
    meta = dict(isaac=(Path(os.environ["ISAAC_PATH"])/"VERSION").read_text().strip(),
                physics_hz=HZ, stride=STRIDE, prefix=PREFIX, horizon=HORIZON,
                batch_size=batch_size, smoke=smoke, files={})
    for split in splits:
        specs, actions = sample(split)
        n, b = SPLITS[split]
        if actions.shape != (n, b, PREFIX+HORIZON, 2):
            raise ValueError(f"Invalid action shape for {split}")
        if smoke:
            specs, actions = specs[:3], actions[:3]
        actions = np.asarray(actions, dtype=np.float32)
        if not np.all(actions[:, :, :PREFIX] == actions[:, :1, :PREFIX]):
            raise ValueError("Branches must share the initial probe")
        print(f"[PhysX] {split}", flush=True)
        xy = simulate(specs, actions, batch_size)
        spread = float(np.abs(xy[:, :, :PREFIX+1]-xy[:, :1, :PREFIX+1]).max())
        rest_error = float(max(np.abs(xy[i, :, 0] - markers(np.array(
            [*s["center"], Z, 0., 0., np.sin(s["yaw"]/2), np.cos(s["yaw"]/2)]),
            s["width"])).max() for i, s in enumerate(specs)))
        print("Max rest tag shift and branch mismatch (m):", rest_error, spread, flush=True)
        if spread > .0001:
            raise RuntimeError(f"Initial probe mismatch between branches: {spread} m")
        path = out / (split+".npz")
        np.savez_compressed(path, xy=xy, actions=actions)
        meta["files"][path.name] = dict(worlds=len(specs), branches=b, max_prefix_delta_m=spread,
                                         max_rest_shift_m=rest_error,
                                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n",
                                     encoding="utf8", newline="\n")
