"""Bake the asset subtree into indexed triangle batches for the offline viewer.

These are surface samples of the USD shapes. Primitive collision geometry
remains analytic in the underlying scene. Coordinates here are world metres.
"""

import json

import numpy as np


def _box(side):
    p = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * (side/2)
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i+1) % 4
        faces.extend(([i, j, i+4], [j, j+4, i+4]))
    return p, np.asarray(faces)


def _round(radius, height=None, axis="Z", sides=48):
    """Lathe with two cap centres for a cylinder or two poles for a sphere."""
    if height is None:
        lat = np.linspace(-np.pi/2, np.pi/2, 15)[1:-1]
        rings = zip(radius*np.cos(lat), radius*np.sin(lat))
        half, n = radius, 28
    else:
        half, n = height/2, sides
        rings = [(radius, -half), (radius, half)]
    t = 2*np.pi*np.arange(n)/n
    rows = [np.column_stack((r*np.cos(t), r*np.sin(t), np.full(n, z))) for r, z in rings]
    p = np.vstack([*rows, [0., 0., -half], [0., 0., half]])
    p = np.roll(p, {"X": 1, "Y": 2, "Z": 0}[axis], axis=1)
    faces = []
    for i in range(n):
        j = (i+1) % n
        faces.append([len(p)-2, j, i])
        for _ in range(len(rows)-1):
            faces.extend(([i, j, i+n], [j, j+n, i+n]))
            i, j = i+n, j+n
        faces.append([len(p)-1, i, j])
    return p, np.asarray(faces)


def _srgb(linear):
    a = np.clip(np.asarray(linear, dtype=float), 0., 1.)
    return np.where(a <= .0031308, 12.92*a, 1.055*a**(1/2.4)-.055).round(5).tolist()


def save(stage, out):
    from pxr import Usd, UsdGeom as G, UsdPhysics as P

    root = stage.GetPrimAtPath("/World/Asset")
    if not root:
        raise ValueError("Missing /World/Asset")
    cache, batches = G.XformCache(), []
    for prim in Usd.PrimRange(root):
        if prim.IsA(G.Cube):
            p, f = _box(G.Cube(prim).GetSizeAttr().Get())
        elif prim.IsA(G.Sphere):
            p, f = _round(G.Sphere(prim).GetRadiusAttr().Get())
        elif prim.IsA(G.Cylinder):
            g = G.Cylinder(prim)
            p, f = _round(g.GetRadiusAttr().Get(), g.GetHeightAttr().Get(), g.GetAxisAttr().Get())
        elif prim.IsA(G.Mesh):
            g = G.Mesh(prim)
            if not np.all(np.asarray(g.GetFaceVertexCountsAttr().Get()) == 3):
                raise ValueError(f"Triangulate {prim.GetPath()} before export")
            p = np.asarray(g.GetPointsAttr().Get(), dtype=float)
            f = np.asarray(g.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        else:
            continue

        geom = G.Gprim(prim)
        colors = geom.GetDisplayColorAttr().Get()
        color = _srgb(colors[0] if colors else [.5, .5, .5])
        hidden = geom.ComputeVisibility() == G.Tokens.invisible
        name = prim.GetName()
        collider = prim.HasAPI(P.CollisionAPI) and P.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        # These contacts are part of the NumPy cloth solver.
        if name.startswith("Canopy") and prim.IsA(G.Mesh):
            collider = True

        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        linear, translation = matrix[:3, :3], matrix[3, :3]
        if (np.linalg.det(linear) < 0) != (geom.GetOrientationAttr().Get() == G.Tokens.leftHanded):
            f = f[:, ::-1]
        if not len(f) or f.min() < 0 or f.max() >= len(p):
            raise ValueError(f"Invalid triangle indices at {prim.GetPath()}")

        def emit(label, points, collision, invisible):
            world = points @ linear + translation
            batches.append(dict(name=label, vertices=world.round(6).ravel().tolist(),
                                indices=f.ravel().tolist(), color=color,
                                collider=bool(collision), hidden=bool(invisible)))

        emit(name, p, collider, hidden)
        if name == "Probe" and prim.IsA(G.Sphere):
            from .canopy import RADIUS
            emit("ProbeShell", p*(RADIUS/G.Sphere(prim).GetRadiusAttr().Get()), True, True)

    if not batches:
        raise ValueError("No supported asset geometry")
    (out/"mesh.json").write_text(json.dumps(batches, separators=(",", ":"), allow_nan=False),
                                 encoding="utf-8")
