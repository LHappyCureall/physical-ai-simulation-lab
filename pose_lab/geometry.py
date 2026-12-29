"""Compound solids in metres. Body frames use the volume centroid at mid-height."""
import numpy as np
from visual_lab.spec import COLORS as VISUAL_COLORS

HZ, FLOOR, CELL, HEIGHT = 120, .100, .026, .032
PADDLE = (.024, .052, .014)
COLORS = VISUAL_COLORS[:3]
MASS = np.array([.165, .195, .220])
GRID = ([(0, 0), (0, 1), (0, 2), (1, 0)],
        [(0, 1), (1, 1), (2, 1), (1, 0)],
        [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)])
CELLS = tuple((g-np.mean(g, axis=0))*CELL for g in GRID)


def _material(stage, friction, restitution, color=None):
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics as P, UsdShade
    name = f'/World/Mat_{round(friction*1000)}_{round(restitution*1000)}'
    if color is not None:
        name += '_'+'_'.join(str(round(c*255)) for c in color)
    mat = UsdShade.Material.Get(stage, name)
    if mat:
        return mat
    mat = UsdShade.Material.Define(stage, name)
    props = P.MaterialAPI.Apply(mat.GetPrim())
    props.CreateStaticFrictionAttr(float(friction))
    props.CreateDynamicFrictionAttr(float(friction))
    props.CreateRestitutionAttr(float(restitution))
    mix = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    mix.CreateFrictionCombineModeAttr('average')
    mix.CreateRestitutionCombineModeAttr('average')
    if color is not None:
        shader = UsdShade.Shader.Define(stage, name+'/Paint')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.72)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def _box(stage, path, position, size, mat, visual):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P, UsdShade
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    prim = cube.GetPrim()
    P.CollisionAPI.Apply(prim)
    shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    shape.CreateContactOffsetAttr(.0005)
    shape.CreateRestOffsetAttr(0.)
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(mat, materialPurpose='physics')
    if visual:
        binding.Bind(mat)
    return prim


def surface_box(stage, path, position, size, friction, restitution):
    return _box(stage, path, position, size, _material(stage, friction, restitution), False)


def body(stage, path, index, position, quat, visual=False, *, layout=CELLS):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(quat[3]), Gf.Vec3d(*map(float, quat[:3]))))
    parent = xform.GetPrim()
    P.RigidBodyAPI.Apply(parent)
    mass = P.MassAPI.Apply(parent)
    mass.CreateMassAttr(float(MASS[index]))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., 0.))
    cfg = PhysxSchema.PhysxRigidBodyAPI.Apply(parent)
    cfg.CreateLinearDampingAttr(.05)
    cfg.CreateAngularDampingAttr(.10)
    cfg.CreateSleepThresholdAttr(0.)
    cfg.CreateSolverPositionIterationCountAttr(12)
    cfg.CreateSolverVelocityIterationCountAttr(4)
    PhysxSchema.PhysxContactReportAPI.Apply(parent).CreateThresholdAttr(0.)
    mat = _material(stage, .27, .22, COLORS[index] if visual else None)
    for k, (x, y) in enumerate(layout[index]):
        _box(stage, f'{path}/Tile_{k}', (x, y, 0.), (CELL, CELL, HEIGHT), mat, visual)
    return parent
