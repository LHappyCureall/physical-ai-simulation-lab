"""Instrument cabinet and instrument tray with interchangeable internal stops.

Both runs receive the same position targets. The stop is a USD joint limit
inside the mechanism, so a short-travel unit has the same exterior at rest.
"""

import numpy as np


OAK = (.395, .17, .069)
DARK = (.135, .052, .026)
MAPLE = (.708, .404, .166)
TEAL = (.016, .18, .19)
JADE = (.044, .335, .326)
BRASS = (.924, .526, .149)
BONE = (.948, .827, .592)
RECESS = .028  # The closed pull stays inside the worktop envelope.
PIN_X = .011


def _anchor(kind, size):
    w, d, h = size
    if kind == "drawer":
        return (0., RECESS/2, h/2)
    if kind == "door":
        return (-w/2+PIN_X, -d/2+RECESS+.009, h/2)
    raise ValueError(f"Unknown mechanism {kind}")


def _stroke(kind, size):
    """Positive magnitude in metres or degrees."""
    return .72*size[1] if kind == "drawer" else 82.


def _command(t):
    def ramp(u):
        s = min(1., max(0., u))
        return s*s*(3.-2.*s)
    return ramp((t-.35)/.85) - ramp((t-1.90)/.80)


class _Rig:
    def __init__(self, stage, root, size, bad, kind):
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P
        from asset_lab.parts import xform

        angular = kind == "door"
        self.path = root + ("/Leaf" if angular else "/Tray")
        self.stroke = _stroke(kind, size)
        center = _anchor(kind, size)
        body = xform(stage, self.path, center).GetPrim()
        P.RigidBodyAPI.Apply(body)
        P.MassAPI.Apply(body).CreateMassAttr(1.25 if angular else .95)
        cfg = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        cfg.CreateSolverPositionIterationCountAttr(16)
        cfg.CreateSolverVelocityIterationCountAttr(4)
        cfg.CreateSleepThresholdAttr(0.)

        # The supplied parent is translated. Body 0 is the fixed world.
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(root))
        anchor = matrix.Transform(Gf.Vec3d(*map(float, center)))
        joint_type = P.RevoluteJoint if angular else P.PrismaticJoint
        joint = joint_type.Define(stage, root+"/Guide")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        joint.CreateAxisAttr("Z" if angular else "Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, anchor)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
        stop = (24. if bad else 86.) if angular else (.22 if bad else .76)*size[1]
        joint.CreateLowerLimitAttr(-float(stop))
        joint.CreateUpperLimitAttr(.25 if angular else .0008)
        drive = P.DriveAPI.Apply(joint.GetPrim(), "angular" if angular else "linear")
        drive.CreateTypeAttr("acceleration")
        drive.CreateStiffnessAttr(3600.)
        drive.CreateDampingAttr(120.)
        drive.CreateMaxForceAttr(10. if angular else 32.)
        self.target = drive.CreateTargetPositionAttr(0.)

    def before(self, t, dt):
        self.target.Set(-float(self.stroke)*_command(t))


def _shell(stage, root, size):
    from asset_lab.parts import box, xform
    w, depth, h = size
    d = depth-RECESS
    root += "/Housing"
    xform(stage, root, (0, RECESS/2, 0))
    # Recessed sides leave clearance for the full swing of the hinge stile.
    box(stage, root+"/Kick", (0, .014, .006), (w-.04, d-.065, .012), DARK, True)
    box(stage, root+"/Sill", (0, .013, .018), (w, d-.026, .012), OAK, True)
    box(stage, root+"/Top", (0, -RECESS/2+.0003, h-.007),
        (w, depth-.0006, .014), MAPLE, True)
    box(stage, root+"/TopEdge", (0, -d/2-RECESS+.0003, h-.011),
        (w, .0006, .002), BRASS)
    box(stage, root+"/Back", (0, d/2-.007, h/2+.005),
        (w-.032, .014, h-.038), OAK, True)
    for sign, side in ((-1, "Left"), (1, "Right")):
        box(stage, root+"/"+side, (sign*(w/2-.008), .013, h/2+.005),
            (.016, d-.026, h-.038), OAK, True)
        box(stage, root+"/"+side+"Edge", (sign*(w/2-.008), -d/2+.0255, h/2+.005),
            (.016, .001, h-.038), MAPLE)
    return root, d


def _pull(stage, root, center, vertical):
    from asset_lab.parts import box, cylinder
    x, y, z = center
    stride = np.array([0., 0., .047] if vertical else [.047, 0., 0.])
    for i, sign in enumerate((-1, 1)):
        post = np.array(center)+stride*sign
        cylinder(stage, root+"/Rosette"+str(i), post-[0., .001, 0.], .011, .002,
                 DARK, axis="Y")
        box(stage, root+"/Stand"+str(i), post-[0., .0075, 0.],
            (.009, .015, .009), BRASS, True)
    span = (.011, .011, .125) if vertical else (.125, .011, .011)
    box(stage, root+"/Pull", (x, y-.0205, z), span, BRASS, True)


def drawer(stage, root, size, bad):
    """A sliding tray with a floor, sidewalls, back wall and full-width fascia."""
    from asset_lab.parts import box
    root, size = str(root), tuple(map(float, size))
    w, d, h = size
    housing, d = _shell(stage, root, size)
    rig = _Rig(stage, root, size, bad, "drawer")
    tray = rig.path

    def board(name, x, y, z, dims, color):
        box(stage, tray+"/"+name, (x, y, z-h/2), dims, color, True)

    board("Front", 0, -d/2+.007, h/2+.004, (w-.004, .014, h-.046), TEAL)
    board("Floor", 0, -.007, .037, (w-.052, d-.042, .012), MAPLE)
    board("Back", 0, d/2-.034, h/2, (w-.076, .012, h-.086), OAK)
    for i, sign in enumerate((-1, 1)):
        board("Side"+str(i), sign*(w/2-.032), -.007, h/2,
              (.012, d-.042, h-.086), OAK)
        box(stage, housing+"/Runner"+str(i), (sign*(w/2-.018), .003, h/2),
            (.004, d-.066, .013), BRASS)
    box(stage, tray+"/Inset", (0, -d/2-.001, .004), (w-.045, .002, h-.082), JADE)
    box(stage, tray+"/Rule", (0, -d/2-.0024, .046-h/2), (w-.044, .001, .002), BRASS)
    _pull(stage, tray, (0., -d/2-.002, .004), False)
    return rig


def door(stage, root, size, bad):
    """A hinged front with a recessed shelf and a vertical pull."""
    from asset_lab.parts import box, cylinder
    root, size = str(root), tuple(map(float, size))
    w, d, h = size
    housing, d = _shell(stage, root, size)
    box(stage, housing+"/Shelf", (0, .014, h*.49), (w-.032, d-.061, .012), MAPLE, True)
    box(stage, housing+"/ShelfEdge", (0, .014-(d-.061)/2, h*.49), (w-.033, .002, .008), BRASS)
    rig = _Rig(stage, root, size, bad, "door")
    leaf = rig.path
    mid = w/2-PIN_X
    box(stage, leaf+"/Panel", (mid, 0, .004), (w-.004, .016, h-.046), TEAL, True)
    box(stage, leaf+"/Inlay", (mid, -.009, .004), (w-.065, .002, h-.106), JADE)
    for i in range(6):
        box(stage, leaf+f"/Flute{i}", (.053+i*.013, -.0115, .004),
            (.005, .003, h-.128), TEAL)
    for i, sign in enumerate((-1, 1)):
        z = sign*(h/2-.073)
        cylinder(stage, leaf+"/Hinge"+str(i), (0, 0, z), .010, .051, BRASS)
        cylinder(stage, leaf+"/Band"+str(i), (0, 0, z), .0105, .008, DARK)
    box(stage, leaf+"/Label", (mid, -.011, h/2-.092), (.080, .002, .025), BRASS)
    box(stage, leaf+"/Tag", (mid, -.0125, h/2-.092), (.070, .001, .016), BONE)
    _pull(stage, leaf, (w-.066, -.010, .004), True)
    return rig


def score(kind, size, poses):
    """Read centre + xyzw samples evenly spaced from 0 to 3 s in the parent frame.

    Stages are consecutive. A unit must balance and open, stay open, then
    return to the closed stop. All gates use poses, never drive targets.
    """
    anchor = _anchor(kind, size)
    p = np.asarray(poses, dtype=float)
    if p.ndim != 2 or p.shape[1] != 7 or len(p) < 31 or not np.isfinite(p).all():
        raise ValueError("Expected a finite [frames, 7] pose trace")
    q = p[:, 3:]
    if not np.allclose(np.linalg.norm(q, axis=1), 1., atol=1e-4):
        raise ValueError("Invalid rotation quaternion")
    t = np.linspace(0., 3., len(p))
    offset = p[:, :3]-anchor
    angular = kind == "door"
    if angular:
        angle = np.degrees(2*np.arctan2(q[:, 2], q[:, 3]))
        opening = (180.-angle) % 360.-180.
        guide, tilt = offset, q[:, :2]
    else:
        opening = -offset[:, 1]
        guide, tilt = offset[:, [0, 2]], q[:, :3]
    guide_error = np.linalg.norm(guide, axis=1)
    tilt_error = np.linalg.norm(tilt, axis=1)
    aligned = guide_error.max() < .003 and tilt_error.max() < np.sin(np.radians(1.))
    rest = t <= .30
    balanced = (np.linalg.norm(offset[rest], axis=1).max() < .002
                and np.linalg.norm(q[rest, :3], axis=1).max() < np.sin(np.radians(.5)))
    stroke = _stroke(kind, size)
    travel = opening[(t >= .35) & (t <= 1.35)].max()
    hold = opening[(t >= 1.40) & (t <= 1.85)].min()
    terminal = np.abs(opening[t >= 2.90]).max()
    bounded = opening.min() >= -.04*stroke and opening.max() <= 1.10*stroke
    stages = 0
    if balanced and aligned and bounded and travel >= .90*stroke:
        stages = 1
        if hold >= .88*stroke:
            stages = 2
            if terminal <= (2. if angular else .004):
                stages = 3
    factor = 1. if angular else 1000.
    return dict(passed=stages == 3, stages=stages, balanced=bool(balanced),
                unit="deg" if angular else "mm", travel=float(factor*travel),
                hold=float(factor*hold), terminal=float(factor*terminal),
                opening_fraction=float(travel/stroke), guide_error_mm=float(1000*guide_error.max()))
