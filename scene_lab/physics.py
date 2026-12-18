"""V10. Independent reference, reconstruction and faulty-twin fixtures in PhysX."""
import json
import numpy as np

from . import hinges, implements
from .protocol import HZ, STEPS, KINDS, VARIANTS, names, layout


def dimensions(root, split):
    sizes, found = [], []
    for i, name in enumerate(names(split)):
        folder = root/name
        pred = json.loads((folder/"objects.json").read_text(encoding="utf8"))
        ids = json.loads((folder/"metrics.json").read_text(encoding="utf8"))["assignment"]
        row, present = [], []
        for k, obj in enumerate(layout(split, i)[:len(KINDS)]):
            # Missing or unbuildable predictions occupy empty probe slots.
            j = ids[k]
            dims = np.array([0., 0., 0.] if j is None else pred[j]["size"])
            minimum = ((.22, .16, .15), (.23, .12, .20), (.12, .12, .08), (.21, .10, .025))[k]
            ok = bool(np.isfinite(dims).all() and (dims >= minimum).all() and
                      (dims <= [.62, .48, .56]).all())
            row.append([obj["size"], dims.tolist(), dims.tolist()])
            present.append([True, ok, ok])
        sizes.append(row)
        found.append(present)
    return np.asarray(sizes), np.asarray(found)


def _film(stage, dest):
    from pxr import Gf, UsdGeom
    from isaacsim.sensors.experimental.rtx import CameraSensor
    sensors = []
    for k, kind in enumerate(KINDS):
        (dest/"frames"/kind).mkdir(parents=True)
        path = "/World/View_"+kind
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateHorizontalApertureAttr(20.)
        camera.CreateVerticalApertureAttr(20.*456/960)
        camera.CreateFocalLengthAttr(20.)
        camera.CreateClippingRangeAttr((.01, 8.))
        x, y, z = [(.0, -.08, .10), (-.05, -.20, .205), (0, 0, .19), (-.085, 0, .025)][k]
        angle = np.deg2rad([32, 24, 44, 48][k])
        target = Gf.Vec3d(x, 4.*k+y, z)
        eye = target+Gf.Vec3d(0., -2.21*np.cos(angle), 2.21*np.sin(angle))
        camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
        sensors.append(CameraSensor(path, resolution=(456, 960), annotators=["rgb"]))
    return sensors


def run(world, stage, split, dest, root, film):
    from PIL import Image
    import omni.physics.tensors as tensors
    import omni.usd
    from asset_lab.parts import xform, box

    sizes, valid = dimensions(root, split)
    stage.RemovePrim("/World/Support")
    rigs, centers, keys = [], [], []
    for i, k, j in np.argwhere(valid):
        idx = int(i), int(k), int(j)
        kind = KINDS[k]
        path = f"/World/Fixture_{i}_{kind}_{j}"
        center = (float([-2.5, -.54, .54][j]+6.*(i%4)), float(4.*k+17.*(i//4)), 0.)
        xform(stage, path, center)
        if kind == "tool":
            box(stage, path+"/Surface", (0, 0, -.08), (1.06, .94, .16), (.4, .4, .4), True).MakeInvisible()
        module = hinges if k < 2 else implements
        rig = getattr(module, kind)(stage, path, sizes[idx].tolist(), j==2)
        rigs.append(rig)
        centers.append(center)
        keys.append(idx)
    world.reset()
    sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(),
                                          backend="physx")
    sim.set_subspace_roots("/")
    bodies = [sim.create_rigid_body_view(r.path) for r in rigs]
    if not all(b.count == 1 for b in bodies):
        raise ValueError("Unresolved probe body")
    sensors = _film(stage, dest) if film else []
    if film:
        for _ in range(18):
            world.render()
    pose = np.zeros((*valid.shape, STEPS+1, 7), np.float64)
    for step in range(STEPS+1):
        if step:
            for rig in rigs:
                rig.before(step/HZ, 1/HZ)
            world.step(render=False)
        for key, center, body in zip(keys, centers, bodies):
            pose[key][step] = body.get_transforms()[0]
            pose[key][step, :3] -= center
        if film and step % 4 == 0:
            for _ in range(4):
                world.render()
            for cam, kind in zip(sensors, KINDS):
                rgb = cam.get_data("rgb")[0].numpy()[:, :, :3].copy()
                Image.fromarray(rgb).save(dest/"frames"/kind/f"{step//4:04d}.jpg", quality=96, subsampling=0)
        if step % HZ == 0:
            print(step, len(keys), "active probes", flush=True)
    np.savez_compressed(dest/"traces.npz", pose=pose, valid=valid, sizes=sizes,
                        t=np.arange(STEPS+1)/HZ, scenes=names(split), kinds=KINDS, variants=VARIANTS)
