"""Capture only opaque surfaces, with labels and two evaluation cameras stored apart."""
import json
import numpy as np
from pxr import Gf, Usd, UsdGeom as G
from isaacsim.sensors.experimental.rtx import CameraSensor
from asset_lab.parts import box, cylinder, xform
from . import hinges, implements
from .protocol import FOCAL, HEIGHT, KINDS, WIDTH, layout, names, views


def extra(stage, kind, size):
    """Distinct topology sets in development and evaluation. No shape hints in the views."""
    w, d, h = size
    coral, apricot, blue = (.86, .14, .046), (.95, .5, .11), (.08, .22, .41)
    index = 0

    def block(center, dims, color):
        nonlocal index
        index += 1
        box(stage, "/Item/Part"+str(index), center, dims, color)

    if kind == "post":
        block((0, 0, .1*h), (w, d, .2*h), blue)
        cylinder(stage, "/Item/Stem", (0, 0, .6*h), d*.35, h*.8, coral)
    elif kind == "stair":
        for i in range(4):
            block(((i-1.5)*w/4, 0, h*(i+1)/8), (w/4, d, h*(i+1)/4),
                  apricot if i%2 else blue)
    elif kind == "arch":
        for s in [-1, 1]:
            block((s*.39*w, 0, .39*h), (.22*w, d, .78*h), coral)
        block((0, 0, .89*h), (w, d, .22*h), apricot)
    elif kind == "spool":
        for i, (z, r, l) in enumerate([(.09, .50, .18), (.5, .205, .64), (.91, .5, .18)]):
            cylinder(stage, "/Item/Ring"+str(i), (0, 0, z*h), d*r, h*l, blue if i==1 else apricot)
    elif kind == "fork":
        block((0, -.37*d, h/2), (w, .26*d, h), blue)
        for i in [-1, 0, 1]:
            block((i*.41*w, .13*d, h*.36), (.18*w, .74*d, h*.72), apricot)
    elif kind == "cross":
        block((0, 0, h/2), (.26*w, d, h), coral)
        for i in [-1, 1]:
            block((i*.315*w, 0, h/2), (.37*w, d*.28, h), blue)
    elif kind == "well":
        for i in [-1, 1]:
            block((0, i*.405*d, h/2), (w, d*.19, h), blue)
            block((i*.435*w, 0, h/2), (.13*w, d*.62, h), apricot)
    elif kind == "elbow":
        block((-.37*w, 0, h/2), (w*.26, d, h), coral)
        block((.13*w, 0, .155*h), (.74*w, d, .31*h), blue)
    else:
        raise ValueError(kind)


def shapes(spec):
    # Copy local geometry from a separate, unstepped mechanism. Do not copy the
    # controller, targets, loose payload, joints, contacts or labels to the scanner.
    kind, size = spec["kind"], spec["size"]
    stage = Usd.Stage.CreateInMemory()
    xform(stage, "/Item")
    path = "/Item"
    shift = np.zeros(3)
    if kind in KINDS:
        mod = hinges if kind in KINDS[:2] else implements
        getattr(mod, kind)(stage, path, size, False)
        if kind == "container":
            path += "/Bin"
        elif kind == "tool":
            path += "/Rake"
            shift[0] = -implements.FRONT+size[0]/2
    else:
        extra(stage, kind, size)
    cache, parts = G.XformCache(), []
    for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
        m = np.asarray(cache.GetLocalToWorldTransform(p))
        if p.IsA(G.Cube):
            size = (np.diag(m)[:3]*G.Cube(p).GetSizeAttr().Get()).tolist()
            axis = None
        elif p.IsA(G.Cylinder):
            g = G.Cylinder(p)
            size = [g.GetRadiusAttr().Get(), g.GetHeightAttr().Get()]
            axis = g.GetAxisAttr().Get()
        else:
            continue
        color = list(G.Gprim(p).GetDisplayColorAttr().Get()[0])
        parts.append(dict(center=(m[3, :3]+shift).tolist(), size=size, axis=axis, color=color))
    return parts


def assemble(stage, objects):
    G.Xform.Define(stage, "/World/Scan")
    for i, obj in enumerate(objects):
        root = f"/World/Scan/Object_{i}"
        frame = xform(stage, root, (*obj["xy"], 0.))
        frame.AddRotateZOp().Set(float(np.rad2deg(obj["yaw"])))
        obj["parts"] = shapes(obj)
        for j, p in enumerate(obj["parts"]):
            path = root+f"/Shape_{j}"
            if p["axis"]:
                cylinder(stage, path, p["center"], *p["size"], p["color"], axis=p["axis"])
            else:
                box(stage, path, p["center"], p["size"], p["color"])


def run(world, stage, split, dest):
    tripod = G.Xform.Define(stage, "/World/Tripod").MakeMatrixXform()
    cam = G.Camera.Define(stage, "/World/Tripod/Camera")
    cam.CreateHorizontalApertureAttr(20.)
    cam.CreateVerticalApertureAttr(20.*HEIGHT/WIDTH)
    cam.CreateFocalLengthAttr(20.*FOCAL/WIDTH)
    cam.CreateClippingRangeAttr((.015, 50.))
    world.reset()
    sensor = CameraSensor("/World/Tripod/Camera", resolution=(HEIGHT, WIDTH),
                          annotators=["rgb", "distance_to_image_plane"])
    K = np.array([[FOCAL, 0., WIDTH/2], [0., FOCAL, HEIGHT/2], [0., 0., 1.]])
    for _ in range(18):
        world.render()
    for i, name in enumerate(names(split)):
        if i:
            stage.RemovePrim("/World/Scan")
            world.render()
        objects = layout(split, i)
        assemble(stage, objects)
        out = dest/name
        out.mkdir()
        (out/"oracle.json").write_text(json.dumps(objects, indent=1, allow_nan=False)+"\n")
        rgb, depth, T = [], [], []
        for j, (eye, target, up) in enumerate(views()):
            transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target),
                                                Gf.Vec3d(*up)).GetInverse()
            tripod.Set(transform)
            for _ in range(14 if j==0 else 8):
                world.render()
            image = sensor.get_data("rgb")[0].numpy()[:, :, :3].copy()
            d = sensor.get_data("distance_to_image_plane")[0].numpy().reshape(HEIGHT, WIDTH)
            if image.shape != (HEIGHT, WIDTH, 3) or image.std() < 5 or np.nanmin(d) < 1.:
                raise ValueError(f"Invalid capture {name}/{j}")
            rgb.append(image)
            # Quantize at 0.1 mm. 65535 indicates distant background.
            depth.append(np.clip(np.rint(10000*d), 0, 65535).astype(np.uint16))
            T.append(np.asarray(transform).T @ np.diag([1., -1., -1., 1.]))
        for label, s in [("input", slice(7)), ("held", slice(7, 9))]:
            np.savez_compressed(out/(label+".npz"), rgb=rgb[s], depth=depth[s], K=K, T=T[s])
        print("Captured", name, len(rgb), "views", flush=True)
