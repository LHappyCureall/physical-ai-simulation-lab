"""V13 full-rate trajectories from independent frictionless arenas in CPU PhysX."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .protocol import DRAG, HZ, LIMIT, RESTITUTION, SPLITS, WALL_E, sample


THICKNESS = .08
CONTACT_OFFSET = .0005
BOUNCE_THRESHOLD = .03
ITERATIONS = (8, 4)


def _stage(initial, attrs, centers):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics as P, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    P.SetStageKilogramsPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(HZ)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    scene = P.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(0.)
    cfg = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    cfg.CreateEnableGPUDynamicsAttr(False)
    cfg.CreateBroadphaseTypeAttr("MBP")
    cfg.CreateSolverTypeAttr("TGS")
    cfg.CreateEnableStabilizationAttr(False)
    cfg.CreateTimeStepsPerSecondAttr(HZ)
    cfg.CreateEnableCCDAttr(True)
    cfg.CreateBounceThresholdAttr(BOUNCE_THRESHOLD)

    def material(name, restitution):
        mat = UsdShade.Material.Define(stage, f"/World/{name}")
        props = P.MaterialAPI.Apply(mat.GetPrim())
        props.CreateStaticFrictionAttr(0.)
        props.CreateDynamicFrictionAttr(0.)
        props.CreateRestitutionAttr(float(restitution))
        mix = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        mix.CreateFrictionCombineModeAttr("average")
        mix.CreateRestitutionCombineModeAttr("average")
        return mat

    def collider(geom, xy, surface):
        geom.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), 0.))
        prim = geom.GetPrim()
        P.CollisionAPI.Apply(prim)
        shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        shape.CreateContactOffsetAttr(CONTACT_OFFSET)
        shape.CreateRestOffsetAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface, materialPurpose="physics")
        return prim

    surfaces = [material(f"Surface_{i}", e) for i, e in enumerate(RESTITUTION)]
    boundary = material("Boundary", WALL_E)
    edge = LIMIT + THICKNESS / 2
    span = 2 * (LIMIT + THICKNESS)
    walls = [(-edge, 0., THICKNESS, span), (edge, 0., THICKNESS, span),
             (0., -edge, 2*LIMIT, THICKNESS), (0., edge, 2*LIMIT, THICKNESS)]
    for i, center in enumerate(centers):
        for j, (dx, dy, sx, sy) in enumerate(walls):
            wall = UsdGeom.Cube.Define(stage, f"/World/Wall_{i}_{j}")
            wall.CreateSizeAttr(1.)
            collider(wall, center + [dx, dy], boundary)
            wall.AddScaleOp().Set(Gf.Vec3f(sx, sy, .3))
        for j, (mass, radius, category) in enumerate(attrs[i]):
            sphere = UsdGeom.Sphere.Define(stage, f"/World/Ball_{i*attrs.shape[1]+j}")
            sphere.CreateRadiusAttr(float(radius))
            prim = collider(sphere, center + initial[i, j, :2], surfaces[int(category)])
            P.RigidBodyAPI.Apply(prim)
            P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateEnableCCDAttr(True)
            body.CreateLockedPosAxisAttr(4)  # lock Z
            body.CreateLockedRotAxisAttr(7)  # translation only
            body.CreateSleepThresholdAttr(0.)
            body.CreateLinearDampingAttr(DRAG)
            body.CreateAngularDampingAttr(0.)
            body.CreateSolverPositionIterationCountAttr(ITERATIONS[0])
            body.CreateSolverVelocityIterationCountAttr(ITERATIONS[1])
    return stage


def _batch(initial, attrs, actions):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdUtils

    b, ticks, n, _ = actions.shape
    side = int(np.ceil(np.sqrt(b)))
    k = np.arange(b)
    centers = (1.5 * (np.column_stack((k % side, k // side)) - (side-1)/2)).astype(np.float32)
    stage = _stage(initial, attrs, centers)
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    sid = key.ToLongInt()
    sim = get_physx_simulation_interface()
    dt = 1. / HZ
    raw = np.empty((ticks+1, b*n, 5), np.float32)
    try:
        sim.attach_stage(sid)
        sim.simulate(dt, 0.)  # create the views at rest, before setting initial velocities
        sim.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id=sid, backend="physx")
        view.set_subspace_roots("/")
        bodies = view.create_rigid_body_view("/World/Ball_*")
        order = np.array([int(p.rsplit("_", 1)[1]) for p in bodies.prim_paths])
        np.testing.assert_array_equal(np.sort(order), np.arange(b*n))
        np.testing.assert_allclose(bodies.get_masses().ravel(), attrs[..., 0].ravel()[order], rtol=1e-5)
        ids = np.arange(b*n, dtype=np.uint32)
        vel = np.zeros((b*n, 6), np.float32)
        vel[:, :2] = initial.reshape(-1, 4)[order, 2:]
        bodies.set_velocities(vel, ids)
        # Prepack contiguous per-tick commands in the PhysX tensor view's body order.
        force = np.zeros((ticks, b*n, 3), np.float32)
        force[..., :2] = actions.transpose(1, 0, 2, 3).reshape(ticks, b*n, 2)[:, order]
        for t in range(ticks+1):
            raw[t, :, :3] = bodies.get_transforms()[:, :3]
            raw[t, :, 3:] = bodies.get_velocities()[:, :2]
            if t == ticks:
                break
            # Force in N at the center of mass, expressed in world coordinates.
            bodies.apply_forces_and_torques_at_position(force[t], None, None, ids, True)
            sim.simulate(dt, (1+t)*dt)
            sim.fetch_results()
        del bodies, view
    finally:
        sim.detach_stage()
        cache.Erase(key)

    if not np.isfinite(raw).all() or np.max(abs(raw[..., 2])) > 1e-5:
        raise RuntimeError("Nonfinite or out-of-plane motion")
    state = np.empty((b, ticks+1, n, 4), np.float32)
    ordered = raw[:, np.argsort(order)].reshape(ticks+1, b, n, 5).transpose(1, 0, 2, 3)
    state[..., :2] = ordered[..., :2] - centers[:, None, None, :]
    state[..., 2:] = ordered[..., 3:]
    np.testing.assert_allclose(state[:, 0], initial, atol=2e-6)
    if np.max(abs(state[..., :2])) > LIMIT:
        raise RuntimeError("Sphere center escaped its arena")
    return state


def generate(out, splits, batch_size=48, smoke=False, *, layouts=SPLITS, sampler=sample):
    meta = dict(isaac=(Path(os.environ["ISAAC_PATH"])/"VERSION").read_text().strip(),
                physics_hz=HZ, half_width_m=LIMIT, wall_thickness_m=THICKNESS,
                body_restitution=RESTITUTION, wall_restitution=WALL_E, combine="average",
                contact_offset_m=CONTACT_OFFSET, rest_offset_m=0., bounce_threshold_mps=BOUNCE_THRESHOLD,
                gravity=0., friction=0., linear_damping=DRAG, spin=False,
                solver="TGS", iterations=ITERATIONS, ccd=True, device="cpu",
                batch_size=batch_size, smoke=smoke, state=["x_m", "y_m", "vx_mps", "vy_mps"],
                attrs=["mass_kg", "radius_m", "material_index"], actions=["Fx_N", "Fy_N"],
                convention="World-frame COM force at tick t advances state[t] to state[t+1]", files={})
    for split in splits:
        worlds, n, ticks = layouts[split]
        initial, attrs, actions = sampler(split)
        if (initial.shape != (worlds, n, 4) or attrs.shape != (worlds, n, 3)
                or actions.shape != (worlds, ticks, n, 2)
                or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (initial, attrs, actions))
                or (attrs[..., :2] <= 0).any() or not np.isin(attrs[..., 2], np.arange(len(RESTITUTION))).all()):
            raise ValueError(f"Invalid protocol data for {split}")
        if smoke:
            initial, attrs, actions = initial[:3], attrs[:3], actions[:3]
            worlds = len(initial)
        state = np.empty((worlds, ticks+1, n, 4), np.float32)
        speed, depth = 0., 0.
        for start in range(0, worlds, batch_size):
            stop = min(start+batch_size, worlds)
            sl = slice(start, stop)
            state[sl] = _batch(initial[sl], attrs[sl], actions[sl])
            speed = max(speed, float(np.linalg.norm(state[sl, ..., 2:], axis=-1).max()))
            depth = max(depth, float((abs(state[sl, ..., :2]) + attrs[sl, None, :, 1:2]).max() - LIMIT))
            print(f"[PhysX] {split} {stop}/{worlds} | peak {speed:.3f} m/s | "
                  f"max wall overlap {depth*1000:.2f} mm", flush=True)
        path = out / f"{split}.npz"
        np.savez_compressed(path, state=state, attrs=attrs, actions=actions)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        meta["files"][path.name] = dict(worlds=worlds, bodies=n, ticks=ticks,
                                         peak_speed_mps=speed, max_wall_overlap_m=depth,
                                         sha256=digest)
    (out/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n",
                                     encoding="utf8", newline="\n")
