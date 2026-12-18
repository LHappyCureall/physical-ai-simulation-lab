"""Two payload tests in Isaac Sim. Only the geometry of contact changes.

The container has an open cavity or an invisible solid insert. A guided T
tool sweeps a loose block with its transverse blade. Its faulty twin loses
the blade collider and keeps the same visible parts, drive and mass tensor.
"""

import numpy as np


TEAL, JADE = (.014, .16, .17), (.045, .37, .326)
OAK, BRASS = (.48, .228, .082), (.924, .526, .149)
INK, CORAL, CREAM = (.023, .05, .056), (.97, .15, .049), (.95, .845, .66)
WALL, RADIUS, DROP = .013, .028, .225
FRONT, START, GOAL, HALF = -.09, -.01, .24, .019
STROKE = GOAL - HALF - FRONT
HEAD, SHAFT, CLEARANCE = .038, .012, .0015


def _stroke(t):
    def ramp(u):
        x = min(1., max(0., u))
        return x*x*(3.-2.*x)

    return STROKE*ramp((t-.25)/1.45) - .125*ramp((t-1.90)/.55)


class _Rig:
    def __init__(self, root, drive=None):
        self.path = root + "/Payload"
        self.drive = drive

    def before(self, t, dt):
        if self.drive is not None:
            self.drive.Set(float(_stroke(t)))


def _rigid(prim, mass):
    from pxr import PhysxSchema, UsdPhysics as P
    P.RigidBodyAPI.Apply(prim)
    cfg = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    cfg.CreateSolverPositionIterationCountAttr(16)
    cfg.CreateSolverVelocityIterationCountAttr(4)
    properties = P.MassAPI.Apply(prim)
    properties.CreateMassAttr(mass)
    return properties


def container(stage, root, size, bad):
    """A fixed, open bin with five box contacts and a freely dropped sphere."""
    from pxr import PhysxSchema
    from asset_lab.parts import box, sphere, xform
    root = str(root)
    w, d, h = map(float, size)
    path = root + "/Bin"
    xform(stage, path)
    s = WALL
    box(stage, path+"/Base", (0, 0, s/2), (w, d, s), OAK, True)
    for i, sign in enumerate((-1, 1)):
        end = sign*(w-s)/2
        side = sign*(d-s)/2
        box(stage, path+f"/End{i}", (end, 0, (h+s)/2), (s, d, h-s), JADE, True)
        box(stage, path+f"/Wall{i}", (0, side, (h+s)/2), (w-2*s, s, h-s), TEAL, True)
        box(stage, path+f"/Trim{i}", (0, side, h-.004), (w-2*s, s+.0004, .004), BRASS)
        box(stage, path+f"/Badge{i}", (0, side+sign*s/2, .56*h), (.081, .0005, .032), BRASS)
        box(stage, path+f"/Label{i}", (0, side+sign*(s/2+.0003), .56*h), (.071, .0003, .023), CREAM)
    if bad:
        box(stage, path+"/Insert", (0, 0, (s+h)/2), (w-2*s, d-2*s, h-s), INK, True).MakeInvisible()
    rig = _Rig(root)
    ball = sphere(stage, rig.path, (0, 0, h+DROP), RADIUS, CORAL, True)
    # Contact generation must see the approaching support over the full
    # displacement of a 120 Hz step. The rest offset remains zero.
    PhysxSchema.PhysxCollisionAPI(ball.GetPrim()).GetContactOffsetAttr().Set(.027)
    _rigid(ball.GetPrim(), .085)
    return rig


def _guide(stage, path, prim, width, depth, height):
    from pxr import Gf, UsdGeom, UsdPhysics as P

    # A solid box head and a cylindrical shaft. Fix mass properties explicitly
    # so removing a collider cannot change the tool's inertia in the solver.
    mh, ms = .26, .15
    length = width-HEAD
    xh, xs = length/2, -HEAD/2
    cx = (mh*xh+ms*xs)/(mh+ms)
    parallel = mh*(xh-cx)**2 + ms*(xs-cx)**2
    shaft = ms*(3*SHAFT**2 + length**2)/12
    inertia = (mh*(depth**2+height**2)/12 + ms*SHAFT**2/2,
               mh*(HEAD**2+height**2)/12 + shaft + parallel,
               mh*(HEAD**2+depth**2)/12 + shaft + parallel)
    mass = _rigid(prim, mh+ms)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(cx, 0., 0.))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))

    # Local frame 0 is in world coordinates because there is no parent body.
    xyz = UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation()
    joint = P.PrismaticJoint.Define(stage, path)
    joint.CreateBody1Rel().SetTargets([prim.GetPath()])
    joint.CreateAxisAttr("X")
    joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, xyz)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLowerLimitAttr(-.001)
    joint.CreateUpperLimitAttr(STROKE+.004)
    drive = P.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("acceleration")
    drive.CreateStiffnessAttr(4900.)
    drive.CreateDampingAttr(140.)
    drive.CreateMaxForceAttr(28.)
    return drive.CreateTargetPositionAttr(0.)


def tool(stage, root, size, bad):
    """A prismatic drive pushes the rake. The block has no actuator or joint."""
    from asset_lab.parts import box, cylinder, xform
    root = str(root)
    w, d, h = map(float, size)
    path = root+"/Rake"
    frame = xform(stage, path, (FRONT-w/2, 0., CLEARANCE+h/2))
    length = w-HEAD
    cylinder(stage, path+"/Shaft", (-HEAD/2, 0, 0), SHAFT, length, OAK, True, "X")
    for i, x in enumerate((-w/2+.016, w/2-HEAD-.016)):
        cylinder(stage, path+f"/Band{i}", (x, 0, 0), .014, .032, BRASS, axis="X")
    cylinder(stage, path+"/Grip", (-w/2+.082, 0, 0), .015, .10, INK, axis="X")
    for i in range(4):
        cylinder(stage, path+f"/Rib{i}", (-w/2+.046+i*.022, 0, 0), .0155, .004, JADE, axis="X")

    a = length/2
    box(stage, path+"/Blade", (a, 0, 0), (HEAD, d, h), TEAL, not bad)
    box(stage, path+"/Sole", (a, 0, .005-h/2), (HEAD+.0002, d+.0002, .0102), INK)
    box(stage, path+"/Inlay", (a, 0, h/2), (.012, d-.016, .0004), BRASS)
    drive = _guide(stage, root+"/Guide", frame.GetPrim(), w, d, h)

    # The block lies entirely inside the blade's swept area but outside
    # the handle's path. Goal paint is visual only.
    y = -.26*d
    target = root+"/Target"
    xform(stage, target, (GOAL, y, .0001))
    for i, sign in enumerate((-1, 1)):
        box(stage, target+f"/X{i}", (0, sign*.039, 0), (.082, .004, .0002), TEAL)
        box(stage, target+f"/Y{i}", (sign*.039, 0, 0), (.004, .074, .0002), TEAL)
    rig = _Rig(root, drive)
    payload = box(stage, rig.path, (START, y, HALF+.0005), (2*HALF,)*3, CORAL, True)
    _rigid(payload.GetPrim(), .09)
    return rig


def score(kind, size, poses):
    """Consecutive stages using only the payload's local 3 s pose trace."""
    p = np.asarray(poses, dtype=float)
    if p.ndim != 2 or p.shape[1] != 7 or len(p) < 31 or not np.isfinite(p).all():
        raise ValueError("Expected finite [frames, 7] samples")
    if not np.allclose(np.linalg.norm(p[:, 3:], axis=1), 1., atol=1e-4):
        raise ValueError("Invalid rotation quaternion")
    t = np.linspace(0., 3., len(p))
    x, y, z = p[:, :3].T
    w, d, h = map(float, size)
    drift = np.linalg.norm(p[t >= 2.5, :3]-p[-1, :3], axis=1).max()
    if kind == "container":
        # First check a real drop, then clear the rim, then stay on the floor.
        release = abs(z[0]-(h+DROP)) < .01 and np.hypot(x[0], y[0]) < .01
        drop = z[0]-z[t <= .5].min()
        inside = ((np.abs(x)+RADIUS <= w/2-WALL) & (np.abs(y)+RADIUS <= d/2-WALL)
                  & (z+RADIUS < h) & (z >= WALL+RADIUS-.004))
        stages = (release and drop > .10 and z.min() >= WALL+RADIUS-.004, np.any(inside[t <= .8]),
                  inside[t >= 1.].all() and np.max(abs(z[t >= 1.]-WALL-RADIUS)) < .004)
        extras = dict(drop_mm=1000*float(drop), min_height_mm=1000*float(z.min()),
                      final_height_mm=1000*float(z[-1]),
                      rim_clearance_mm=1000*float(h-z[-1]-RADIUS))
    elif kind == "tool":
        # Register a sweep from rest, then entry, then retention after retraction.
        lane = -.26*d
        rest = np.linalg.norm(p[t <= .2, :3]-(START, lane, HALF), axis=1).max()
        error = np.hypot(x-GOAL, y-lane)
        on_floor = np.max(abs(z-HALF)) < .005
        stages = (rest < .004 and on_floor and x[t <= 1.].max()-START >= .04,
                  np.min(error[t <= 1.9]) < .020, np.max(error[t >= 2.]) < .020)
        extras = dict(travel_mm=1000*float(x[-1]-x[0]), goal_error_mm=1000*float(error[-1]),
                      lateral_mm=1000*float(abs(y[-1]-lane)))
    else:
        raise ValueError(f"Unknown test {kind}")
    count = 0
    for passed in stages:
        if not passed:
            break
        count += 1
    if count == 3 and drift >= .004:
        count = 2
    return dict(passed=count == 3, stages=count, drift_mm=1000*float(drift), **extras)
