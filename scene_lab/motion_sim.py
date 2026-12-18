"""V11 articulated panels in Isaac Sim. The estimator never imports this file."""
import json
import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics as P
from asset_lab.parts import box, xform
from .motion_protocol import (Z, HEIGHT, THICKNESS, MASS, HZ, TAG_OFFSET, TAG_X, SNAPS,
    FRAMES, VARIANTS, WIDTH_PX, HEIGHT_PX, FOCAL, rotation, force, cases, markers)


def _quat(yaw):
    return Gf.Quatf(float(np.cos(yaw/2)), 0., 0., float(np.sin(yaw/2)))


def panel(path, model):
    """Author a self-contained USD at the local origin, with a world-anchored joint."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    P.SetStageKilogramsPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    center = np.asarray(model["center"])
    w, yaw = model["width"], model["yaw"]
    obj = xform(stage, "/World/Panel", [*center, Z])
    obj.AddOrientOp().Set(_quat(yaw))
    body = obj.GetPrim()
    P.RigidBodyAPI.Apply(body)
    P.MassAPI.Apply(body).CreateMassAttr(float(model.get("mass", MASS)))
    cfg = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
    cfg.CreateSolverPositionIterationCountAttr(16)
    cfg.CreateSolverVelocityIterationCountAttr(4)
    cfg.CreateSleepThresholdAttr(0.)
    cfg.CreateLinearDampingAttr(0.)
    cfg.CreateAngularDampingAttr(0.)
    box(stage, "/World/Panel/Face", (0, 0, 0), (w, THICKNESS, HEIGHT),
        (.055, .135, .215), True)
    for tag, x, color in [("Red", -TAG_X*w, (.86, .013, .008)),
                          ("Green", TAG_X*w, (.012, .77, .028))]:
        box(stage, "/World/Panel/"+tag, (x, TAG_OFFSET+.0005, 0), (.03, .001, .03), color)
    box(stage, "/World/Panel/Pull", (0., -.027, 0.), (.065, .032, .018), (.73, .73, .73))
    # The grey frame provides visual context only. The guide constrains one moving panel.
    for side in (-1, 1):
        box(stage, "/World/Side"+str(side+1), (side*.297, .124, Z),
            (.026, .22, .39), (.32, .36, .42))
    for sign in (-1, 1):
        box(stage, "/World/Cap"+str(sign+1), (0., .124, Z+sign*.183),
            (.574, .22, .024), (.41, .46, .5))
    box(stage, "/World/Back", (0., .237, Z), (.612, .02, .39), (.084, .093, .105))
    box(stage, "/World/Plinth", (0., .138, .0225), (.57, .20, .045), (.09, .12, .15))
    if model["kind"] == "slide":
        j = P.PrismaticJoint.Define(stage, "/World/Guide")
        j.CreateAxisAttr("X")
        angle = np.arctan2(*model["axis"][::-1])
        offset, anchor = np.zeros(2), center
        limit = .41
    elif model["kind"] == "hinge":
        j = P.RevoluteJoint.Define(stage, "/World/Guide")
        j.CreateAxisAttr("Z")
        angle = yaw
        anchor = np.array(model["pivot"])
        offset = rotation(yaw).T @ (anchor-center)
        limit = 115.
    else:
        raise ValueError("Missing fitted joint")
    j.CreateBody1Rel().SetTargets([body.GetPath()])
    j.CreateLocalPos0Attr(Gf.Vec3f(float(anchor[0]), float(anchor[1]), Z))
    j.CreateLocalPos1Attr(Gf.Vec3f(float(offset[0]), float(offset[1]), 0.))
    j.CreateLocalRot0Attr(_quat(angle))
    j.CreateLocalRot1Attr(_quat(angle-yaw))
    j.CreateLowerLimitAttr(-limit)
    j.CreateUpperLimitAttr(limit)
    stage.GetRootLayer().Save()


def _sensor(stage):
    from isaacsim.sensors.experimental.rtx import CameraSensor
    tripod = UsdGeom.Xform.Define(stage, "/World/Tripod").MakeMatrixXform()
    path = "/World/Tripod/Camera"
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateHorizontalApertureAttr(20.)
    camera.CreateVerticalApertureAttr(20.*HEIGHT_PX/WIDTH_PX)
    camera.CreateFocalLengthAttr(20.*FOCAL/WIDTH_PX)
    camera.CreateClippingRangeAttr((.01, 1.6))
    camera_sensor = CameraSensor(path, resolution=(HEIGHT_PX, WIDTH_PX),
                                 annotators=["rgb", "distance_to_image_plane"])
    return tripod, camera_sensor


def _observe(world, sensor, offset, warm):
    tripod, camera = sensor
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0., -.985, .38), Gf.Vec3d(0., 0., Z),
                                       Gf.Vec3d(0., 0., 1.)).GetInverse()
    T = np.asarray(matrix).T @ np.diag([1., -1., -1., 1.])
    tripod.Set(matrix*Gf.Matrix4d().SetTranslate(Gf.Vec3d(*offset)))
    for _ in range(18 if warm else 6):
        world.render()
    rgb = camera.get_data("rgb")[0].numpy()[:, :, :3].copy()
    depth = camera.get_data("distance_to_image_plane")[0].numpy().reshape(HEIGHT_PX, WIDTH_PX)
    if (rgb.shape != (HEIGHT_PX, WIDTH_PX, 3) or rgb.std() < 4
            or np.count_nonzero(np.isfinite(depth) & (depth > 0.)) < 1000):
        raise RuntimeError("Invalid RGB-D frame")
    d = np.where(np.isfinite(depth), depth, 0.)
    return rgb, np.clip(np.rint(d*10000.), 0., 65535.).astype(np.uint16), T


def run(world, stage, split, dest, estimates=None):
    import omni.physics.tensors as tensors
    import omni.usd
    probe = estimates is None
    truth = cases(split)
    n, branches = len(truth), 1 if probe else len(VARIANTS)
    steps = SNAPS[-1]+1 if probe else FRAMES
    if probe:
        (dest/"inputs").mkdir()
        (dest/"truth.json").write_text(json.dumps(truth, indent=1)+"\n", newline="\n")
    else:
        models = json.loads((estimates/"models.json").read_text())
        if len(models) != n or [m["id"] for m in models] != [f"{i:03}" for i in range(n)]:
            raise ValueError("Wrong prediction roster")
    (dest/"usd").mkdir()
    stage.RemovePrim("/World/Support")
    offsets, widths, masses = [], [], []
    for i in range(n*branches):
        k, v = divmod(i, branches)
        spec = truth[k] if v == 0 else models[k][VARIANTS[v]]["model"]
        widths.append(spec["width"])
        masses.append(spec.get("mass", MASS))
        path = dest/"usd"/f"{k:03}_{VARIANTS[v]}.usda"
        panel(path, spec)
        # Run the actual saved layer. Only the test bench origin changes in the batch.
        offset = (2.*(i%6), 2.*(i//6), 0.)
        offsets.append(offset)
        root = f"/World/Unit_{i}"
        parent = xform(stage, root, offset)
        if not parent.GetPrim().GetReferences().AddReference(str(path)):
            raise RuntimeError("USD reference failed")
        prim = stage.GetPrimAtPath(root+"/Guide")
        attr = prim.GetAttribute("physics:localPos0")
        attr.Set(attr.Get()+Gf.Vec3f(*offset))
    world.reset()
    sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(),
                                          backend="physx")
    sim.set_subspace_roots("/")
    bodies = sim.create_rigid_body_view("/World/Unit_*/Panel")
    order = np.array([int(p.split("/")[2].split("_")[-1]) for p in bodies.prim_paths])
    np.testing.assert_array_equal(np.sort(order), np.arange(n*branches))
    np.testing.assert_allclose(bodies.get_masses().ravel(), np.array(masses)[order], atol=1e-5)
    ids = np.arange(n*branches, dtype=np.uint32)
    poses = np.empty((n*branches, steps, 7), np.float64)
    if probe:
        sensor = _sensor(stage)
        data = [[] for _ in range(n)]
    for tick in range(steps):
        if tick:
            action = np.tile(np.asarray(force(tick-1, probe), np.float32), (len(ids), 1))
            bodies.apply_forces_and_torques_at_position(action, None, None, ids, True)
            world.step(render=False)
        poses[order, tick] = bodies.get_transforms()
        poses[:, tick, :3] -= offsets
        if probe and tick in SNAPS:
            for i in range(n):
                data[i].append(_observe(world, sensor, offsets[i], tick == 0 and i == 0))
            print("RTX snapshots", tick, n, flush=True)
    if not np.isfinite(poses).all() or np.max(np.abs(poses[..., 2]-Z)) > .002:
        raise RuntimeError("Invalid planar simulation")
    points = np.array([markers(p, w) for p, w in zip(poses, widths)])
    if probe:
        K = np.array([[FOCAL, 0., WIDTH_PX/2], [0., FOCAL, HEIGHT_PX/2], [0., 0., 1.]])
        for i, row in enumerate(data):
            rgb, depth, transforms = zip(*row)
            np.savez_compressed(dest/"inputs"/f"{i:03}.npz", rgb=rgb, depth=depth, K=K, T=transforms[0])
        np.savez_compressed(dest/"probe.npz", time=np.arange(steps)/HZ, pose=poses, markers=points)
    else:
        np.savez_compressed(dest/"replay.npz", time=np.arange(steps)/HZ,
            pose=poses.reshape(n, branches, steps, 7), markers=points.reshape(n, branches, steps, 2, 2),
            mass=np.array(masses).reshape(n, branches), variants=VARIANTS)
    print("PhysX complete", split, n, "cases", branches, "branches", flush=True)
