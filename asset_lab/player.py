"""A three-drive turntable with measured rigid-body motion, in SI units."""
import numpy as np

EYE = (.59, -1.19, .73)
TARGET = (0., -.01, .203)
ROOT = "/World/Asset/"
ANCHORS = [(0., .171, .132), (-.047, 0., .077), (.163, .097, .110)]
NAMES = ["Lid", "Platter", "Arm"]


def ramp(t, start, duration):
    u = float(np.clip((t-start)/duration, 0., 1.))
    return u*u*(3.-2.*u)


def command(t):
    """Lid and arm angles (degrees) and platter velocity (degrees/s)."""
    opening = ramp(t, .08, .83) - ramp(t, 3.12, .77)
    spin = ramp(t, .46, .72) - ramp(t, 2.76, .65)
    cue = ramp(t, 1.14, .72) - ramp(t, 2.34, .68)
    return (-65*opening, -200*spin, -29*cue)


def build(stage):
    from pxr import Gf, PhysxSchema, UsdPhysics as P
    from .parts import box, cylinder as primitive, sphere, xform, mesh
    from .snapshot import _round

    def cylinder(stage, path, pos, radius, height, color, collision=False, axis="Z"):
        if collision or axis != "Z":
            return primitive(stage, path, pos, radius, height, color, collision, axis)
        points, faces = _round(radius, height, axis, sides=96)
        return mesh(stage, path, points+pos, faces, color)

    xform(stage, "/World/Asset")
    ink = (.013, .023, .031)
    vinyl = (.008, .012, .018)
    teal, aqua = (.02, .197, .205), (.052, .39, .36)
    brass, oak = (.93, .548, .183), (.37, .155, .063)
    cream, ember = (.93, .839, .63), (.98, .151, .042)
    for i, x in enumerate((-.194, .194)):
        for j, y in enumerate((-.133, .133)):
            cylinder(stage, ROOT+f"Foot{i}{j}", (x, y, .009), .021, .018, ink)
    box(stage, ROOT+"Walnut", (0, 0, .042), (.464, .355, .048), oak, True)
    box(stage, ROOT+"Trim", (0, 0, .059), (.465, .356, .003), brass)
    box(stage, ROOT+"Deck", (0, 0, .067), (.457, .347, .005), teal)
    box(stage, ROOT+"Badge", (0, -.178, .04), (.055, .0015, .016), ink)
    for i, h in enumerate([5, 8, 12, 6, 9, 4, 11, 7]):
        box(stage, ROOT+f"Bar{i}", ((i-3.5)*.005, -.179, .04), (.002, .001, h*.001), brass)
    for i, r in enumerate([.015, .009]):
        x = .199-.04*i
        cylinder(stage, ROOT+f"Dial{i}", (x, -.143, .078), r, .018, brass)
        cylinder(stage, ROOT+f"Cap{i}", (x, -.143, .087), .9*r, .002, ink)
        box(stage, ROOT+f"Tick{i}", (x, -.143+.45*r, .0883), (.001, .8*r, .001), cream)
    cylinder(stage, ROOT+"Button", (-.202, -.145, .073), .011, .009, ember)
    cylinder(stage, ROOT+"Tower", (.163, .097, .084), .022, .028, ink)
    cylinder(stage, ROOT+"Bearing", (.163, .097, .099), .018, .006, brass)
    for i, x in enumerate((-.161, .161)):
        box(stage, ROOT+f"Hinge{i}", (x, .174, .097), (.031, .011, .069), ink)
        cylinder(stage, ROOT+f"Axle{i}", (x, .171, .132), .006, .037, brass, axis="X")

    drives = []
    for i, (name, anchor) in enumerate(zip(NAMES, ANCHORS)):
        path = ROOT+name
        body = xform(stage, path, anchor).GetPrim()
        P.RigidBodyAPI.Apply(body)
        PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateSolverPositionIterationCountAttr(16)
        P.MassAPI.Apply(body).CreateMassAttr([.52, .87, .085][i])
        joint = P.RevoluteJoint.Define(stage, ROOT+name+"Joint")
        joint.CreateBody1Rel().SetTargets([body.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*anchor))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
        joint.CreateAxisAttr("X" if i == 0 else "Z")
        if i != 1:
            joint.CreateLowerLimitAttr([-68., 0., -32.][i])
            joint.CreateUpperLimitAttr(.5)
        drive = P.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("acceleration")
        drive.CreateStiffnessAttr([3600., 0., 4900.][i])
        drive.CreateDampingAttr([120., 54., 140.][i])
        drive.CreateMaxForceAttr([12., 2., 1.][i])
        drives.append(drive.CreateTargetVelocityAttr(0.) if i == 1 else drive.CreateTargetPositionAttr(0.))

    lid = ROOT+"Lid/"
    box(stage, lid+"Panel", (0, -.172, .005), (.452, .344, .009), oak, True)
    box(stage, lid+"Top", (0, -.172, .011), (.44, .332, .003), teal)
    box(stage, lid+"Lining", (0, -.172, -.001), (.433, .32, .003), ink)
    for sign, label in [(-1, "L"), (1, "R")]:
        box(stage, lid+"Edge"+label, (.224*sign, -.172, -.023), (.004, .344, .047), brass, True)
    box(stage, lid+"Front", (0, -.342, -.023), (.446, .004, .047), teal, True)
    box(stage, lid+"Pull", (0, -.348, -.027), (.073, .014, .008), brass)
    for i, w in enumerate([.26, .30, .338, .30, .26]):
        box(stage, lid+f"Line{i}", (0, -.172+(i-2)*.012, -.003), (w, .003, .001), aqua)
    for position, label in [(-.004, "Inner"), (.014, "Outer")]:
        cylinder(stage, lid+label+"Mark", (0, -.172, position), .045, .002, brass)
        cylinder(stage, lid+label+"Spot", (0, -.172, position+.002*np.sign(position)), .04, .002, teal)
        for i, h in enumerate([15, 29, 42, 28, 35, 18, 24]):
            box(stage, lid+label+f"Bar{i}", ((i-3)*.008, -.172, position+.0034*np.sign(position)),
                (.004, h*.001, .001), cream)

    p = ROOT+"Platter/"
    primitive(stage, p+"Rotor", (0, 0, 0), .147, .012, brass, True).MakeInvisible()
    cylinder(stage, p+"Rim", (0, 0, 0), .147, .012, brass)
    cylinder(stage, p+"Vinyl", (0, 0, .007), .149, .003, vinyl)
    for i, r in enumerate([.135, .112, .089, .068]):
        cylinder(stage, p+f"Ring{i}", (0, 0, .0086+i*.00013), r, .00015, (.032, .043, .05))
        cylinder(stage, p+f"Groove{i}", (0, 0, .0087+i*.00013), r-.001, .00015, vinyl)
    cylinder(stage, p+"Label", (0, 0, .0096), .049, .001, ember)
    cylinder(stage, p+"Hub", (0, 0, .0103), .021, .001, cream)
    cylinder(stage, p+"Pin", (0, 0, .013), .004, .012, brass)
    box(stage, p+"Index", (0, .034, .0104), (.024, .011, .0008), cream)
    for i in range(3):
        box(stage, p+f"Mark{i}", (.018+i*.006, -.027, .0104), (.003, .010, .0008), ink)
    for i in range(6):
        a = i*np.pi/3
        cylinder(stage, p+f"Dot{i}", (.144*np.sin(a), .144*np.cos(a), .0088), .002, .0008, cream)

    arm = ROOT+"Arm/"
    cylinder(stage, arm+"Base", (0, 0, 0), .016, .014, brass)
    cylinder(stage, arm+"Rod", (0, -.081, 0), .004, .265, cream, True, axis="Y")
    cylinder(stage, arm+"Weight", (0, .037, 0), .015, .025, ink, True, axis="Y")
    cylinder(stage, arm+"Band", (0, .049, 0), .0152, .003, brass, axis="Y")
    box(stage, arm+"Head", (0, -.210, -.004), (.018, .030, .013), ember, True)
    box(stage, arm+"Cartridge", (0, -.218, -.013), (.010, .013, .006), ink)
    sphere(stage, arm+"Tip", (0, -.221, -.017), .0015, cream)
    return Player(drives)


class Player:
    def __init__(self, drives):
        self.drives = drives
        self.angle = 0.
        self.now = 0.

    def start(self):
        import omni.physics.tensors as tensors
        import omni.usd
        self.sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(),
                                                  backend="physx")
        self.sim.set_subspace_roots("/")
        self.parts = [self.sim.create_rigid_body_view(ROOT+n) for n in NAMES]
        for view, mass in zip(self.parts, [.52, .87, .085]):
            np.testing.assert_allclose(view.get_masses(), mass, rtol=1e-5)

    def before(self, t, dt):
        self.now = t
        for drive, target in zip(self.drives, command(t)):
            drive.Set(target)

    def sample(self):
        pose = np.array([body.get_transforms()[0] for body in self.parts])
        rpm = -self.parts[1].get_velocities()[0, 5]*30/np.pi
        angles = np.rad2deg(2*np.arctan2(pose[[0, 1, 2], [3, 5, 5]], pose[:, 6]).astype(float))
        lid, disk, arm = (angles+180) % 360 - 180
        self.angle += (disk-self.angle+180) % 360 - 180
        targets = command(self.now)
        return dict(lid_deg=-lid, arm_deg=-arm, rpm=rpm, platter_deg=-self.angle,
                    pivot_mm=1000*np.linalg.norm(pose[:, :3]-ANCHORS, axis=1).max(),
                    lid_target=-targets[0], arm_target=-targets[2], rpm_target=-targets[1]/6.)


def validate(arrays):
    lid, arm, rpm, spin, err = (np.asarray(arrays[k]) for k in
                                ("lid_deg", "arm_deg", "rpm", "platter_deg", "pivot_mm"))
    if not np.isfinite([lid, arm, rpm, spin, err]).all() or err.max() > .8:
        raise ValueError("Pivot lost or trajectory invalid")
    if not (62 < lid.max() < 68.1 and 27 < arm.max() < 31 and max(abs(lid[-1]), abs(arm[-1])) < 1):
        raise ValueError("Lid and arm must open, cue and return")
    if not (32 < rpm.max() < 35 and abs(rpm[-1]) < .5 and 400 < spin[-1] < 500):
        raise ValueError("Invalid turntable speed or angular travel")
    if np.any(lid[arm > 5] < 55):
        raise ValueError("Tonearm moved with lid closed")
    return dict(lid_peak_deg=float(lid.max()), arm_peak_deg=float(arm.max()),
                peak_rpm=float(rpm.max()), turns=float(spin[-1]/360), max_pivot_mm=float(err.max()))
