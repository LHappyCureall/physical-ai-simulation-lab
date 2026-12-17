"""Independent planar arenas simulated with Isaac Sim CPU PhysX.

Only stage construction and stepping import Isaac. The episode sampler and
split manifest can be inspected with regular Python and NumPy.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


HZ, FPS, FRAMES = 240, 30, 180
LIMIT, RESTITUTION = .6, .8
SPLITS = {"train": {2: 256, 3: 256, 4: 256},
          "val": {3: 48, 4: 48}, "test": {4: 64, 6: 64, 8: 64}}


def _vectors(rng, size, low, high):
    angles = rng.uniform(-np.pi, np.pi, size=size)
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    return unit * rng.uniform(low, high, size=size)[..., None]


def sample(seed, count, n):
    """Draw all interventions independently of the initial states and outcomes."""
    if count < 1 or n not in (2, 3, 4, 6, 8):
        raise ValueError("Invalid world dimensions")
    rng, act = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    attrs = rng.uniform([.12, .035], [.38, .065], (count, n, 2)).astype(np.float32)
    initial = np.empty((count, n, 4), np.float32)
    for state, radii in zip(initial, attrs[:, :, 1]):
        xy, v = state[:, :2], state[:, 2:]
        for i, radius in enumerate(radii):
            limit = LIMIT - radius - .02
            for _ in range(1000):
                p = rng.uniform(-limit, limit, 2)
                if np.all(np.linalg.norm(xy[:i]-p, axis=1) > radii[:i] + radius + .02):
                    xy[i] = p
                    break
            else:
                raise RuntimeError("Placement failed")
        v[:] = _vectors(rng, n, .2, .9)
        # A random pair aims across a common chord. The initial impulse may
        # change either path. No trajectories are filtered by future contact.
        if rng.random() < .75:
            i, j = rng.choice(n, 2, replace=False)
            axis = xy[j] - xy[i]
            axis /= np.linalg.norm(axis)
            v[i], v[j] = axis*rng.uniform(.2, .9), -axis*rng.uniform(.2, .9)
    action = np.zeros((count, FRAMES, n, 2), np.float32)
    times = np.arange(0, FRAMES, 30)
    body = act.integers(n, size=(count, len(times)))
    action[np.arange(count)[:, None], times, body] = _vectors(act, body.shape, .025, .07)
    return initial, attrs, action


def _stage(initial, attrs, offset):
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
    threshold = getattr(cfg, "CreateBounceThresholdVelocityAttr", None)
    if threshold:
        threshold(.03)
    mat = UsdShade.Material.Define(stage, "/World/Surface")
    props = P.MaterialAPI.Apply(mat.GetPrim())
    props.CreateStaticFrictionAttr(0.)
    props.CreateDynamicFrictionAttr(0.)
    props.CreateRestitutionAttr(RESTITUTION)

    def collider(geom, xy):
        geom.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), 0.))
        prim = geom.GetPrim()
        P.CollisionAPI.Apply(prim)
        shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        shape.CreateContactOffsetAttr(.0005)
        shape.CreateRestOffsetAttr(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
        return prim

    for i, center in enumerate(offset):
        for j, (dx, dy, sx, sy) in enumerate([
            (-.64, 0., .08, 1.36), (.64, 0., .08, 1.36),
            (0., -.64, 1.20, .08), (0., .64, 1.20, .08),
        ]):
            wall = UsdGeom.Cube.Define(stage, f"/World/Wall_{i}_{j}")
            wall.CreateSizeAttr(1.)
            collider(wall, center + [dx, dy])
            wall.AddScaleOp().Set(Gf.Vec3f(sx, sy, .3))
        for j, (mass, radius) in enumerate(attrs[i]):
            sphere = UsdGeom.Sphere.Define(stage, f"/World/Ball_{i*attrs.shape[1]+j}")
            sphere.CreateRadiusAttr(float(radius))
            prim = collider(sphere, center + initial[i, j, :2])
            P.RigidBodyAPI.Apply(prim)
            P.MassAPI.Apply(prim).CreateMassAttr(float(mass))
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateSleepThresholdAttr(0.)
            rb.CreateLinearDampingAttr(0.)
            rb.CreateAngularDampingAttr(0.)
            rb.CreateSolverPositionIterationCountAttr(8)
            rb.CreateSolverVelocityIterationCountAttr(4)
    return stage, .03 if threshold else None


def _batch(initial, attrs, action):
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdUtils

    b, n = initial.shape[:2]
    # Separate arenas by 1.5 m on a centered grid, retaining precision.
    idx = np.arange(b)
    offset = ((np.stack((idx % 8, idx // 8), axis=-1)-3.5)*1.5).astype(np.float32)
    stage, threshold = _stage(initial, attrs, offset)
    cache = UsdUtils.StageCache.Get()
    key = cache.Insert(stage)
    sid = key.ToLongInt()
    sim = get_physx_simulation_interface()
    dt = 1 / HZ
    out = np.empty((FRAMES+1, b*n, 4), np.float32)
    try:
        sim.attach_stage(sid)
        # Initialize the scene at rest, outside the recorded time interval.
        sim.simulate(dt, 0.)
        sim.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id=sid, backend="physx")
        view.set_subspace_roots("/")
        bodies = view.create_rigid_body_view("/World/Ball_*")
        order = np.array([int(p.rsplit("_", 1)[1]) for p in bodies.prim_paths])
        np.testing.assert_array_equal(np.sort(order), np.arange(b*n))
        np.testing.assert_allclose(bodies.get_masses().ravel(), attrs[:, :, 0].ravel()[order], rtol=1e-5)
        ids = np.arange(b*n, dtype=np.uint32)
        vel = np.zeros((b*n, 6), np.float32)
        vel[:, :2] = initial.reshape(-1, 4)[order, 2:]
        bodies.set_velocities(vel, ids)
        force = np.zeros((b*n, 3), np.float32)
        for t in range(FRAMES+1):
            pos = bodies.get_transforms()[:, :3]
            if np.max(np.abs(pos[:, 2])) > 1e-5:
                raise RuntimeError("Sphere escaped the XY plane")
            out[t, order, :2] = pos[:, :2] - offset[order // n]
            out[t, order, 2:] = bodies.get_velocities()[:, :2]
            if t == FRAMES:
                break
            if t % 30 == 0:
                force[:, :2] = HZ * action[:, t].reshape(-1, 2)[order]
                bodies.apply_forces_and_torques_at_position(force, None, None, ids, True)
            for k in range(HZ // FPS):
                sim.simulate(dt, (1+t*(HZ//FPS)+k)*dt)
                sim.fetch_results()
        del bodies, view
    finally:
        sim.detach_stage()
        cache.Erase(key)
    state = out.reshape(FRAMES+1, b, n, 4).transpose(1, 0, 2, 3)
    np.testing.assert_allclose(state[:, 0], initial, atol=1e-6)
    if not np.isfinite(state).all() or np.max(abs(state[..., :2]) + attrs[:, None, :, 1:]) > LIMIT+.02:
        raise RuntimeError("Invalid trajectory or wall escape")
    return state, threshold


def generate(out, scale=1., smoke=False, batch_size=64):
    meta = dict(isaac=(Path(os.environ["ISAAC_PATH"])/"VERSION").read_text().strip(),
                physics_hz=HZ, fps=FPS, frames=FRAMES, half_width_m=LIMIT, restitution=RESTITUTION,
                gravity=0., friction=0., damping=0., batch_size=batch_size, scale=scale, smoke=smoke,
                state=["x", "y", "vx", "vy"], attrs=["mass", "radius"], action=["Jx", "Jy"], files={})
    for split_id, (split, sizes) in enumerate(SPLITS.items()):
        for n, count in sizes.items():
            rows = 3 if smoke else max(1, round(count*scale))
            seed = 2026121800 + 10*split_id + n
            initial, attrs, action = sample(seed, rows, n)
            state = np.empty((rows, FRAMES+1, n, 4), np.float32)
            filename = f"{split}_{n}.npz"
            for start in range(0, rows, batch_size):
                sl = slice(start, start+batch_size)
                state[sl], threshold = _batch(initial[sl], attrs[sl], action[sl])
                print(f"[PhysX] {filename} {min(start+batch_size, rows)}/{rows}", flush=True)
            meta["bounce_threshold_mps"] = threshold
            path = out / filename
            np.savez_compressed(path, state=state, attrs=attrs, action=action)
            meta["files"][filename] = dict(seed=seed, rows=rows, bodies=n,
                                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf8")
