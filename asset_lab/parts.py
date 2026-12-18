"""Procedural studio parts. Coordinates in metres, colours in linear RGB."""
import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt


def _translate(geom, center):
    geom.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    return geom


def xform(stage, path, center=(0, 0, 0)):
    return _translate(UsdGeom.Xform.Define(stage, path), center)


def paint(geom, color, collision=False, metal=0., roughness=.57):
    stage = geom.GetPrim().GetStage()
    rgb = Gf.Vec3f(*map(float, color))
    geom.CreateDisplayColorAttr([rgb])
    label = "".join(f"{round(255*v):02x}" for v in (*color, metal, roughness))
    path = "/World/Looks/P" + label
    mat = UsdShade.Material.Get(stage, path)
    if not mat:
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Paint")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        cfg = PhysxSchema.PhysxCollisionAPI.Apply(geom.GetPrim())
        cfg.CreateRestOffsetAttr(0.)
        cfg.CreateContactOffsetAttr(.0008)
    return geom


def box(stage, path, center, size, color, collision=False):
    g = _translate(UsdGeom.Cube.Define(stage, path), center)
    g.CreateSizeAttr(1.)
    g.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    return paint(g, color, collision)


def cylinder(stage, path, center, radius, height, color, collision=False, axis='Z'):
    g = _translate(UsdGeom.Cylinder.Define(stage, path), center)
    g.CreateRadiusAttr(float(radius))
    g.CreateHeightAttr(float(height))
    g.CreateAxisAttr(axis)
    return paint(g, color, collision)


def sphere(stage, path, center, radius, color, collision=False):
    g = _translate(UsdGeom.Sphere.Define(stage, path), center)
    g.CreateRadiusAttr(float(radius))
    return paint(g, color, collision)


def mesh(stage, path, points, triangles, color):
    g = UsdGeom.Mesh.Define(stage, path)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))
    g.CreateFaceVertexCountsAttr([3]*len(triangles))
    g.CreateFaceVertexIndicesAttr(np.asarray(triangles, dtype=np.int32).ravel().tolist())
    g.CreateDoubleSidedAttr(True)
    g.CreateSubdivisionSchemeAttr("none")
    return paint(g, color)
