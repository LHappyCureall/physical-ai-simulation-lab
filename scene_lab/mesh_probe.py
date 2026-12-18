"""Drop into the actual occupied volume with no fitted template or joint model."""
import numpy as np

from .implements import DROP, RADIUS, WALL
from .protocol import HZ, STEPS, ORIGIN, PITCH, layout, names

MODES = ("truth", "one", "multi")


def run(world, stage, split, dest, root):
    from pxr import PhysxSchema, UsdPhysics as P
    import omni.physics.tensors as tensors
    import omni.usd
    from asset_lab.parts import box, mesh, sphere, xform
    from .surface import load_grid, surface
    stage.RemovePrim("/World/Support")
    origins, paths, counts = [], [], []
    for i, name in enumerate(names(split)):
        task = layout(split, i)[2]
        for j, mode in enumerate(MODES):
            origin = np.array([3.*j, 2.5*i, 0.])
            origins.append(origin)
            base = f"/World/Volume_{i}_{j}"
            xform(stage, base, origin)
            grid = load_grid(root/name/"volumes.npz", mode)
            vertices, triangles = surface(grid, ORIGIN, PITCH)
            counts.append(len(triangles))
            if len(triangles):
                geom = mesh(stage, base+"/Surface", vertices, triangles, (.08, .32, .3))
                P.CollisionAPI.Apply(geom.GetPrim())
                P.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("none")
                props = PhysxSchema.PhysxCollisionAPI.Apply(geom.GetPrim())
                props.CreateRestOffsetAttr(0.)
                props.CreateContactOffsetAttr(.0008)
            # The safety floor keeps a completely missed bin observable. A ball
            # here rests at 28 mm and fails the 41 ± 6 mm support criterion.
            box(stage, base+"/Support", (0, 0, -.10), (2.2, 1.5, .20), (.5, .5, .5), True)
            paths.append(base+"/Ball")
            g = sphere(stage, paths[-1], (*task["xy"], task["size"][2]+DROP),
                       RADIUS, (.96, .14, .04), True).GetPrim()
            P.RigidBodyAPI.Apply(g)
            P.MassAPI.Apply(g).CreateMassAttr(.085)
            PhysxSchema.PhysxCollisionAPI(g).GetContactOffsetAttr().Set(.027)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(g)
            body.CreateSolverPositionIterationCountAttr(16)
            body.CreateSolverVelocityIterationCountAttr(4)
    world.reset()
    sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(),
                                          backend="physx")
    sim.set_subspace_roots("/")
    balls = [sim.create_rigid_body_view(path) for path in paths]
    if any(b.count != 1 for b in balls):
        raise ValueError("Expected one sphere per mesh")
    poses = np.empty((len(balls), STEPS+1, 7), float)
    for step in range(STEPS+1):
        if step:
            world.step(render=False)
        poses[:, step] = [b.get_transforms()[0] for b in balls]
        poses[:, step, :3] -= origins
    np.savez_compressed(dest/"mesh.npz", pose=poses.reshape(-1, len(MODES), STEPS+1, 7),
                        triangles=np.array(counts).reshape(-1, len(MODES)), modes=MODES,
                        scenes=names(split), t=np.arange(STEPS+1)/HZ)


def score(task, pose):
    """Evaluate each full scene using the same release and reference contact band."""
    if pose.shape != (STEPS+1, 7) or not np.isfinite(pose).all():
        raise ValueError("Invalid ball trajectory")
    np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1., atol=1e-4)
    w, d, h = task["size"]
    delta = pose[:, :2] - task["xy"]
    c, s = np.cos(task["yaw"]), np.sin(task["yaw"])
    local = delta @ np.array([[c, -s], [s, c]])
    z = pose[:, 2]
    drop = abs(z[0]-h-DROP)<.01 and np.linalg.norm(delta[0])<.005 and z[0]-z[:61].min()>.10
    inside = (np.abs(local)+RADIUS+WALL < np.array([w, d])*.5).all(1) & (z+RADIUS<h)
    resting = abs(z-(WALL+RADIUS)) <= .006
    drift = np.linalg.norm(pose[-61:, :3]-pose[-1, :3], axis=1).max()
    passed = drop and (inside & resting)[HZ:].all() and drift<.004
    return dict(passed=bool(passed), final_height_mm=float(z[-1]*1000),
                drift_mm=float(drift*1000), minimum_height_mm=float(z.min()*1000))
