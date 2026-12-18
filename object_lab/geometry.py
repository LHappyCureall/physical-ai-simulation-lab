from pose_lab.geometry import CELL, HEIGHT, COLORS, _material, _box

def body(stage, path, index, position, quat, cells, mass, friction, visual=False):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(quat[3]), Gf.Vec3d(*map(float, quat[:3]))))
    parent = xform.GetPrim()
    P.RigidBodyAPI.Apply(parent)
    attr = P.MassAPI.Apply(parent)
    attr.CreateMassAttr(float(mass))
    attr.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., 0.))
    cfg = PhysxSchema.PhysxRigidBodyAPI.Apply(parent)
    cfg.CreateLinearDampingAttr(.05)
    cfg.CreateAngularDampingAttr(.10)
    cfg.CreateSleepThresholdAttr(0.)
    cfg.CreateSolverPositionIterationCountAttr(12)
    cfg.CreateSolverVelocityIterationCountAttr(4)
    PhysxSchema.PhysxContactReportAPI.Apply(parent).CreateThresholdAttr(0.)
    mat = _material(stage, float(friction), .22, COLORS[index] if visual else None)
    for k, (x, y) in enumerate(cells):
        _box(stage, f'{path}/Tile_{k}', (x, y, 0.), (CELL, CELL, HEIGHT), mat, visual)
    return parent
