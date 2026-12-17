"""V5 collision data. Only the stage and integration functions import Kit."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .spec import FPS, FRAMES, HZ, LIMIT, MATERIALS, SHAPES


SPLITS = {"train": 1536, "val": 128, "test": 128}


def sample(seed, count):
    """Return initial state and attributes. No trajectory selection after simulation."""
    rng, materials = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    state = np.empty((count, 4, 6), np.float32)
    attrs = np.empty_like(state)
    attrs[:, :, :3] = SHAPES
    radius = np.where(SHAPES[:, 0] == 1, np.linalg.norm(SHAPES[:, 1:], axis=1), SHAPES[:, 1])
    for s, a in zip(state, attrs):
        idx = materials.integers(len(MATERIALS), size=4)
        while np.all(idx == idx[0]):
            idx = materials.integers(len(MATERIALS), size=4)
        a[:, 3:] = MATERIALS[idx]
        if rng.random() < .72:
            # Nearly aligned, with clearance even for the circumscribed circles.
            gap = rng.uniform(.007, .029, 3)
            s[0, 0] = rng.uniform(-.195, -.145)
            s[1:, 0] = s[0, 0] + np.cumsum(radius[:-1] + radius[1:] + gap)
            s[:, 1] = rng.uniform(-.065, .065) + rng.uniform(-.008, .008, 4)
            s[0, 2:4] = [rng.uniform(.55, 1.05), rng.uniform(-.05, .05)]
            s[1:, 2:4] = rng.uniform(-.022, .022, (3, 2))
            s[:, 4] = rng.uniform(-.23, .23, 4)
            s[:, 5] = rng.uniform(-.65, .65, 4)
        else:
            for i, r in enumerate(radius):
                extent = LIMIT - r - .008
                for _ in range(1000):
                    pos = rng.uniform(-extent, extent)
                    if (np.linalg.norm(pos-s[:i, :2], axis=1) > radius[:i] + r + .006).all():
                        s[i, :2] = pos
                        break
                else:
                    raise RuntimeError("Could not place free bodies")
            direction = rng.uniform(-np.pi, np.pi, 4)
            s[:, 2:4] = np.column_stack((np.cos(direction), np.sin(direction))) * rng.uniform(.24, .84, (4, 1))
            s[:, 4] = rng.uniform(-np.pi, np.pi, 4)
            s[:, 5] = rng.uniform(-5., 5., 4)
    return state, attrs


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
    cfg.CreateBounceThresholdAttr(.03)
    materials = {}

    def collider(geom, xy, friction, restitution):
        geom.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), 0.))
        key = (float(friction), float(restitution))
        if key not in materials:
            mat = UsdShade.Material.Define(stage, f"/World/Material_{len(materials)}")
            props = P.MaterialAPI.Apply(mat.GetPrim())
            props.CreateStaticFrictionAttr(key[0])
            props.CreateDynamicFrictionAttr(key[0])
            props.CreateRestitutionAttr(key[1])
            mix = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            mix.CreateFrictionCombineModeAttr("average")
            mix.CreateRestitutionCombineModeAttr("average")
            materials[key] = mat
        prim = geom.GetPrim()
        P.CollisionAPI.Apply(prim)
        shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        shape.CreateContactOffsetAttr(.0005)
        shape.CreateRestOffsetAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[key], materialPurpose="physics")
        return prim

    x, y = map(float, LIMIT)
    for i, center in enumerate(centers):
        for j, (dx, dy, sx, sy) in enumerate([
            (-x-.02, 0., .04, 2*y+.08), (x+.02, 0., .04, 2*y+.08),
            (0., -y-.02, 2*x, .04), (0., y+.02, 2*x, .04),
        ]):
            wall = UsdGeom.Cube.Define(stage, f"/World/Wall_{i}_{j}")
            wall.CreateSizeAttr(1.)
            collider(wall, center + [dx, dy], .1, .8)
            wall.AddScaleOp().Set(Gf.Vec3f(sx, sy, .06))
        for j, (kind, hx, hy, mass, mu, restitution) in enumerate(attrs[i]):
            path = f"/World/Body_{4*i+j:03d}"
            if kind:
                geom = UsdGeom.Cube.Define(stage, path)
                geom.CreateSizeAttr(1.)
            else:
                geom = UsdGeom.Cylinder.Define(stage, path)
                geom.CreateAxisAttr(UsdGeom.Tokens.z)
                geom.CreateHeightAttr(.020)
                geom.CreateRadiusAttr(float(hx))
            prim = collider(geom, center + initial[i, j, :2], mu, restitution)
            geom.AddRotateZOp().Set(float(np.rad2deg(initial[i, j, 4])))
            if kind:
                geom.AddScaleOp().Set(Gf.Vec3f(2*float(hx), 2*float(hy), .020))
            P.RigidBodyAPI.Apply(prim)
            P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateLockedPosAxisAttr(4)
            body.CreateLockedRotAxisAttr(3)
            body.CreateSleepThresholdAttr(0.)
            body.CreateLinearDampingAttr(.08)
            body.CreateAngularDampingAttr(.08)
            body.CreateSolverPositionIterationCountAttr(16)
            body.CreateSolverVelocityIterationCountAttr(4)
    return stage


def _batch(initial, attrs):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdUtils

    b = len(initial)
    i = np.arange(b)
    centers = ((np.column_stack((i % 8, i // 8))-3.5)*[.75, .5]).astype(np.float32)
    stage = _stage(initial, attrs, centers)
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    sid = key.ToLongInt()
    sim = get_physx_simulation_interface()
    state = np.empty((FRAMES+1, 4*b, 6), np.float32)
    contact = np.zeros((b, FRAMES, 4, 4), np.float32)
    dt, stride = 1 / HZ, HZ // FPS
    try:
        sim.attach_stage(sid)
        sim.simulate(dt, 0.)  # build contact structures at rest
        sim.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id=sid, backend="physx")
        view.set_subspace_roots("/")
        bodies = view.create_rigid_body_view("/World/Body_*")
        order = np.array([int(p.rsplit("_", 1)[1]) for p in bodies.prim_paths])
        np.testing.assert_array_equal(np.sort(order), np.arange(4*b))
        np.testing.assert_allclose(bodies.get_masses().ravel(), attrs[:, :, 3].ravel()[order], rtol=1e-5)

        # Each sensor has just three explicit partners, all in its own arena.
        # A body is never a filter for itself. Walls are absent from the view.
        paths = [f"/World/Body_{j:03d}" for j in range(4*b)]
        neighbors = np.array([[k for k in range(4) if k != j] for j in range(4)])
        filters = [[paths[4*i+k] for k in neighbors[j]] for i in range(b) for j in range(4)]
        pairs = view.create_rigid_contact_view(paths, filters)
        if pairs.sensor_count != 4*b or pairs.filter_count != 3:
            raise RuntimeError("Invalid pair sensor layout")
        sensor = np.array([int(p.rsplit("_", 1)[1]) for p in pairs.sensor_paths])
        np.testing.assert_array_equal(np.sort(sensor), np.arange(4*b))
        indices = (sensor[:, None]//4, sensor[:, None]%4, neighbors[sensor%4])
        vel = np.zeros((4*b, 6), np.float32)
        vel[:, [0, 1, 5]] = initial.reshape(-1, 6)[order][:, [2, 3, 5]]
        bodies.set_velocities(vel, np.arange(4*b, dtype=np.uint32))
        for t in range(FRAMES+1):
            pose, v = bodies.get_transforms(), bodies.get_velocities()
            if np.max(np.abs(pose[:, 2:5])) > 1e-5:
                raise RuntimeError("Out-of-plane motion detected")
            state[t, order, :2] = pose[:, :2] - centers[order//4]
            state[t, order, 2:4] = v[:, :2]
            qz, qw = pose[:, 5], pose[:, 6]
            state[t, order, 4] = np.arctan2(2*qz*qw, qw*qw-qz*qz)
            state[t, order, 5] = v[:, 5]
            if t == FRAMES:
                break
            # A unit dt returns normal impulses (N s), not force (N).
            accumulated = np.zeros((4*b, 3), np.float32)
            for k in range(stride):
                sim.simulate(dt, (1+t*stride+k)*dt)
                sim.fetch_results()
                accumulated += np.linalg.norm(pairs.get_normal_contact_force_matrix(1.), axis=2)
            matrix = contact[:, t]
            matrix[indices] = accumulated
            # Do not double-count the two reciprocal readings.
            matrix[:] = np.maximum(matrix, matrix.swapaxes(1, 2))
        del pairs, bodies, view
    finally:
        sim.detach_stage()
        cache.Erase(key)
    state = state.reshape(FRAMES+1, b, 4, 6).transpose(1, 0, 2, 3)
    np.testing.assert_allclose(state[:, 0], initial, atol=2e-6)
    if not np.isfinite(state).all() or not np.isfinite(contact).all() or (abs(state[..., :2]) > LIMIT).any():
        raise RuntimeError("Invalid or escaped body")
    return state, contact


def generate(out, smoke=False, batch_size=64, confirm=False):
    meta = dict(isaac=(Path(os.environ["ISAAC_PATH"])/"VERSION").read_text().strip(),
                physics_hz=HZ, fps=FPS, frames=FRAMES, half_extent_m=LIMIT.tolist(),
                shapes=SHAPES.tolist(), materials=MATERIALS.tolist(), damping=.08, gravity=0.,
                wall_friction=.1, wall_restitution=.8, combine="average", bounce_threshold_mps=.03,
                solver="TGS", iterations=[16, 4], batch_size=batch_size, smoke=smoke,
                state=["x", "y", "vx", "vy", "yaw_rad", "omega_rad_s"],
                attrs=["box", "hx", "hy", "mass", "friction", "restitution"],
                contact="Sum of pair normal impulse magnitudes in N s per interval, excluding walls",
                files={})
    splits={"confirm":128} if confirm else SPLITS
    for i, (split, size) in enumerate(splits.items(),start=3 if confirm else 0):
        rows = 8 if smoke else size
        seed = 2026121850 + i
        initial, attrs = sample(seed, rows)
        state = np.empty((rows, FRAMES+1, 4, 6), np.float32)
        contact = np.empty((rows, FRAMES, 4, 4), np.float32)
        file = out / f"{split}.npz"
        for start in range(0, rows, batch_size):
            sl = slice(start, start+batch_size)
            state[sl], contact[sl] = _batch(initial[sl], attrs[sl])
            events = np.count_nonzero(contact[sl] > 1e-5)//2
            print(f"[PhysX] {file.name} {min(start+batch_size, rows)}/{rows} | {events} pair intervals", flush=True)
        if not contact.any():
            raise RuntimeError("No object contacts recorded")
        np.savez_compressed(file, state=state, attrs=attrs, contact=contact)
        meta["files"][file.name] = dict(seed=seed, rows=rows, bodies=4,
                                        sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf8")
