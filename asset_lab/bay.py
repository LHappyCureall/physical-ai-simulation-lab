"""Two posed views to a working workshop. Run inside Isaac Sim via asset_run.py."""
import json
import numpy as np

from .catalog import generate
from .recover import fit

# These parameters are only used to render the reference and to grade the result.
REFERENCE = [
    dict(kind="crate", x=-.22, y=-.18, width=.64, depth=.41, height=.35),
    dict(kind="worktable", x=1.06, y=.14, width=1.22, depth=.78, height=.77),
    dict(kind="shelving", x=-1.33, y=.18, width=1.04, depth=.46, height=1.46),
]
VIEWS = [
    ((0., 0., 6.8), (0., 0., 0.), (0., 1., 0.)),
    ((.38, -5.1, 2.64), (0., 0., .59), (0., 0., 1.)),
    ((-1.12, -4.72, 2.21), (0., 0., .65), (0., 0., 1.)),
]
WIDTH, HEIGHT, FOCAL = 960, 540, 960.
BRANCHES = ("source", "recovered", "filled")
OFFSETS = (0., 8., -8.)


def author(out, name, layout):
    """Write a portable Z-up USD assembly using only local references."""
    parts = ['#usda 1.0\n(\n    defaultPrim = "Bay"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n',
             'def Xform "Bay"\n{']
    for spec in layout:
        a = generate(spec["kind"], spec["width"], spec["depth"], spec["height"])
        file = f"{name}_{a.kind}.usda"
        (out/file).write_text(a.usda(), encoding="utf8", newline="\n")
        parts.append(f'''    def Xform "{a.kind}" (
        prepend references = @./{file}@
    )
    {{
        double3 xformOp:translate = ({spec['x']:.10g}, {spec['y']:.10g}, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}''')
    (out/(name+".usda")).write_text("\n".join(parts+["}", ""]), encoding="utf8", newline="\n")


def mount(stage, out, name, offset):
    from pxr import Gf, UsdGeom
    from .parts import paint
    root = UsdGeom.Xform.Define(stage, "/World/"+name)
    root.AddTranslateOp().Set(Gf.Vec3d(offset, 0, 0))
    file = "recovered" if name == "filled" else name
    root.GetPrim().GetReferences().AddReference((out/(file+".usda")).resolve().as_posix())
    for body in root.GetPrim().GetChildren():
        for child in body.GetChildren():
            geom = UsdGeom.Cube(child)
            paint(geom, geom.GetDisplayColorAttr().Get()[0], True)


def camera(stage):
    from pxr import UsdGeom
    mount = UsdGeom.Xform.Define(stage, "/World/Tripod")
    lens = UsdGeom.Camera.Define(stage, "/World/Tripod/Scanner")
    lens.CreateHorizontalApertureAttr(20.)
    lens.CreateVerticalApertureAttr(20.*HEIGHT/WIDTH)
    lens.CreateFocalLengthAttr(20.*FOCAL/WIDTH)
    lens.CreateClippingRangeAttr((.02, 80.))
    return mount.MakeMatrixXform()


def capture(world, sensor, op, index, offset, path):
    from pxr import Gf
    eye, focus, up = VIEWS[index]
    delta = Gf.Vec3d(offset, 0, 0)
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye)+delta, Gf.Vec3d(*focus)+delta,
                                        Gf.Vec3d(*up)).GetInverse()
    op.Set(transform)
    for _ in range(15):
        world.render()
    rgb = sensor.get_data("rgb")[0].numpy()[:, :, :3].copy()
    d = sensor.get_data("distance_to_image_plane")[0].numpy()
    depth = d.reshape(HEIGHT, WIDTH).astype(np.float32)
    T = np.asarray(transform).T @ np.diag([1., -1., -1., 1.])
    T[0, 3] -= offset
    K = np.array([[FOCAL, 0., WIDTH/2], [0., FOCAL, HEIGHT/2], [0., 0., 1.]])
    frame = dict(rgb=rgb, depth=depth, T=T, K=K)
    np.savez_compressed(path, **frame)
    return frame


def run_bay(world, stage, out):
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from pxr import UsdPhysics as P
    import omni.physics.tensors as tensors
    import omni.usd
    from .parts import box, sphere
    author(out, "source", REFERENCE)
    mount(stage, out, "source", 0.)
    op = camera(stage)
    world.reset()
    sensor = CameraSensor("/World/Tripod/Scanner", resolution=(HEIGHT, WIDTH),
                          annotators=["rgb", "distance_to_image_plane"])
    for _ in range(15):
        world.render()
    frames = [capture(world, sensor, op, i, 0., out/f"fit{i}.npz") for i in range(2)]
    layout = fit(frames)
    print("Predicted", layout, flush=True)
    (out/"layout.json").write_text(json.dumps(layout, indent=2)+"\n")
    author(out, "recovered", layout)
    capture(world, sensor, op, 2, 0., out/"hold_source.npz")
    for name, dx in zip(BRANCHES[1:], OFFSETS[1:]):
        slab = box(stage, "/World/Pad_"+name, (dx, 0., -.12), (4.4, 1.6, .24), (.5, .5, .5), True)
        slab.MakeInvisible()
        mount(stage, out, name, dx)
        if name == "filled":
            # Negative control. Keep the object's visible geometry and mass unchanged.
            a = layout[0]
            box(stage, "/World/filled/crate/Plug", (0., 0., a["height"]/2),
                (a["width"]*.90, a["depth"]*.90, a["height"]), (.5, .5, .5), True).MakeInvisible()
        capture(world, sensor, op, 2, dx, out/f"hold_{name}.npz")
    # Use identical release and impulse coordinates across the three worlds.
    paths = []
    for name, dx in zip(BRANCHES, OFFSETS):
        path = "/World/Ball_"+name
        ball = sphere(stage, path, (dx-.22, -.18, .65), .035, (1., .24, .05), True).GetPrim()
        P.RigidBodyAPI.Apply(ball)
        P.MassAPI.Apply(ball).CreateMassAttr(.09)
        paths.extend(["/World/"+name+"/"+k for k in ("crate", "worktable", "shelving")]+[path])
    world.stop()
    world.reset()
    sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(),
                                          backend="physx")
    sim.set_subspace_roots("/")
    bodies = [sim.create_rigid_body_view(path) for path in paths]
    if any(b.count != 1 for b in bodies):
        raise RuntimeError("Expected twelve individual bodies")
    rows = []
    for i in range(361):
        if i == 121:
            for b in bodies[::4]:
                velocity = b.get_velocities().copy()
                velocity[0, 0] += .74
                b.set_velocities(velocity, np.array([0], np.uint32))
        if i:
            world.step(render=False)
        rows.append(np.stack([b.get_transforms()[0] for b in bodies]).reshape(3, 4, 7))
    np.savez_compressed(out/"physics.npz", pose=rows, t=np.arange(361)/120,
                        name=BRANCHES, offset=OFFSETS)
    print("Final poses", rows[-1][:, :, :3], flush=True)
