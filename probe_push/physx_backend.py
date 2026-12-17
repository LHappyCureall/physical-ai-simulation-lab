"""Batched CPU PhysX in Isaac Sim. A fresh, isolated USD stage for each batch."""
import numpy as np
import omni.physics.tensors as tensors
from omni.physx import get_physx_simulation_interface
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils


def build_stage(mass, mu, hz):
    s = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1.)
    UsdPhysics.SetStageKilogramsPerUnit(s, 1.)
    s.SetTimeCodesPerSecond(hz)
    root = UsdGeom.Xform.Define(s, "/World")
    s.SetDefaultPrim(root.GetPrim())
    scene = UsdPhysics.Scene.Define(s, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.CreateEnableGPUDynamicsAttr(False)
    px.CreateBroadphaseTypeAttr("MBP")
    px.CreateSolverTypeAttr("TGS")
    px.CreateEnableStabilizationAttr(False)
    px.CreateTimeStepsPerSecondAttr(hz)
    for i, (m, f) in enumerate(zip(mass, mu)):
        material = UsdShade.Material.Define(s, f"/World/Mat_{i}")
        p = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        p.CreateStaticFrictionAttr(float(f))
        p.CreateDynamicFrictionAttr(float(f))
        p.CreateRestitutionAttr(0.)
        for name, size, pos, color in [
            ("Lane", (24., .23, .04), (11., i * .25, -.02), (.09, .15, .19)),
            ("Block", (.10, .08, .02), (0., i * .25, .0101), (.98, .38, .06)),
        ]:
            cube = UsdGeom.Cube.Define(s, f"/World/{name}_{i}")
            cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
            cube.AddScaleOp().Set(Gf.Vec3f(*size))
            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            prim = cube.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            c = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            c.CreateRestOffsetAttr(0.)
            c.CreateContactOffsetAttr(.0005)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(m))
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSleepThresholdAttr(0.)
        body.CreateLinearDampingAttr(0.)
        body.CreateAngularDampingAttr(0.)
        body.CreateSolverPositionIterationCountAttr(16)
        body.CreateSolverVelocityIterationCountAttr(4)
    return s


def _batch(mass, mu, force, hz):
    stage = build_stage(mass, mu, hz)
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    sid = key.ToLongInt()
    sim = get_physx_simulation_interface()
    dt = 1. / hz
    n = len(mass)
    xyz, velocity = (np.empty((n, hz * 3 + 1, 3), np.float32) for _ in range(2))
    try:
        sim.attach_stage(sid)
        for k in range(hz // 4):
            sim.simulate(dt, k * dt)
            sim.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id=sid, backend="physx")
        view.set_subspace_roots("/")
        bodies = view.create_rigid_body_view("/World/Block_*")
        order = np.array([int(p.rsplit("_", 1)[1]) for p in bodies.prim_paths])
        if not np.array_equal(np.sort(order), np.arange(n)):
            raise RuntimeError(f"PhysX body mismatch {order}")
        np.testing.assert_allclose(bodies.get_masses().reshape(-1), mass[order], rtol=1e-5)
        ids = np.arange(n, dtype=np.uint32)
        pushes = np.zeros((n, 3), np.float32)
        pushes[:, 0] = force[order]
        for k in range(3 * hz + 1):
            xyz[order, k, :] = bodies.get_transforms()[:, :3]
            velocity[order, k, :] = bodies.get_velocities()[:, :3]
            if k == 3 * hz:
                break
            if k < hz // 20:
                bodies.apply_forces_and_torques_at_position(pushes, None, None, ids, True)
            sim.simulate(dt, .25 + k * dt)
            sim.fetch_results()
        xyz[:, :, 1] -= np.arange(n, dtype=np.float32)[:, None] * .25
        del bodies, view
    finally:
        sim.detach_stage()
        cache.Erase(key)
    return dict(xyz=xyz, velocity=velocity)


def simulate(mass, mu, force, hz=240):
    mass, mu, force = (np.asarray(a, dtype=float) for a in (mass, mu, force))
    if (mass.ndim != 1 or not len(mass) or mass.shape != mu.shape or mu.shape != force.shape
            or hz not in (120, 240, 480) or not np.isfinite([mass, mu, force]).all()
            or (mass <= 0).any() or (mu <= 0).any() or (force < 0).any()):
        raise ValueError("Bad scene parameters")
    chunks = []
    for start in range(0, len(mass), 128):
        idx = slice(start, start + 128)
        chunks.append(_batch(mass[idx], mu[idx], force[idx], hz))
        print(f"[physx] {hz} Hz | {min(start+128,len(mass))}/{len(mass)}", flush=True)
    return {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}


def smoke(out):
    print("Building diagnostic stages", flush=True)
    m = np.array([.25, .25, .25, .34, .16])
    mu = np.array([.20, .10, .32, .2, .20])
    force = np.full_like(m, 5.)
    stage = build_stage(m, mu, 240)
    (out / "lanes.usda").write_text(stage.GetRootLayer().ExportToString(), encoding="utf8")
    for hz in [240, 120, 480]:
        r = simulate(m, mu, force, hz)
        print("SMOKE", hz, r["xyz"][:, -1], r["velocity"][:, hz // 20, 0], flush=True)
        np.savez_compressed(out / f"trace_{hz}.npz", **r)
        distance = r["xyz"][:, -1, 0]
        if not (distance[1] > distance[0] > distance[2] > 0 and distance[3] < distance[0] < distance[4]):
            raise RuntimeError("Probe did not respect the ordering in mass and friction.")
    print("Smoke passed", flush=True)
