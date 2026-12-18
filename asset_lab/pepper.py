"""Terracotta pepper. PhysX resolves the pot and floor, then drives a flexible canopy.

The plant is a one-way, small-displacement modal approximation. Its mass is
included in the filled pot. Leaves, peppers and stems have no colliders.
"""

import numpy as np


EYE = (.435, -1.28, .585)
TARGET = (0., 0., .285)
ROOT = "/World/Asset/Planter"
MASS = 2.05
KICKS = ((.35, 1.08), (1.90, -1.08))
SOIL, HEIGHT = .151, .405


class Bending:
    """Stem and leaf oscillators driven by increments of base velocity."""

    def __init__(self):
        self.w = 2*np.pi*np.array([1.96, 4.3])
        self.zeta = np.array([.178, .132])
        self.q = np.zeros(2)
        self.v = np.zeros(2)
        self.base_v = 0.

    def step(self, vx, dt):
        # A velocity jump of the base briefly leaves the plant behind.
        dv = vx - self.base_v
        self.base_v = vx
        spring = -self.w**2*self.q - 2*self.zeta*self.w*self.v
        # The petioles move with the upper stem, in addition to the base.
        self.v[0] += dt*spring[0] - dv
        self.v[1] += dt*spring[1] - (.28*dv + .72*dt*spring[0])
        self.q += dt*self.v


def _grid(n, m, wrap):
    i = np.arange(n*m, dtype=np.int32).reshape(n, m)
    a, b = i[:-1], np.roll(i[:-1], -1, axis=1)
    if not wrap:
        a, b = a[:, :-1], b[:, :-1]
    return np.stack((a, b, a+m, a+m, b, b+m), axis=-1).reshape(-1, 3)


def _pot(stage):
    from pxr import PhysxSchema, UsdPhysics as P, UsdShade
    from .parts import cylinder, mesh, xform

    pot = xform(stage, ROOT, (-.074, 0., .0003)).GetPrim()
    P.RigidBodyAPI.Apply(pot)
    P.MassAPI.Apply(pot).CreateMassAttr(MASS)
    body = PhysxSchema.PhysxRigidBodyAPI.Apply(pot)
    body.CreateSolverPositionIterationCountAttr(16)
    body.CreateSolverVelocityIterationCountAttr(4)

    foot = cylinder(stage, ROOT+"/Core", (0., 0., .075), .073, .15,
                    (.19, .046, .025), True).GetPrim()
    ceramic = UsdShade.Material.Define(stage, "/World/Looks/Earthenware")
    props = P.MaterialAPI.Apply(ceramic.GetPrim())
    props.CreateStaticFrictionAttr(.38)
    props.CreateDynamicFrictionAttr(.31)
    props.CreateRestitutionAttr(.015)
    UsdShade.MaterialBindingAPI.Apply(foot).Bind(ceramic, materialPurpose="physics")

    def lathe(name, profile, color):
        angle = 2*np.pi*np.arange(72)/72
        p = np.array([np.stack((r*np.cos(angle), r*np.sin(angle), z+angle*0.), 1)
                      for z, r in profile])
        mesh(stage, ROOT+"/"+name, p.reshape(-1, 3), _grid(*p.shape[:2], True), color)

    clay = (.54, .132, .068)
    slip = (.94, .68, .381)
    lathe("Clay", [(.003, .072), (.005, .077), (.010, .078), (.124, .100),
                   (.131, .102), (.141, .099), (.153, .096), (.153, .087),
                   (.143, .087)], clay)
    lathe("Rim", [(.126, .099), (.128, .106), (.133, .108), (.158, .108),
                  (.162, .106), (.163, .103), (.163, .094), (.160, .092),
                  (.147, .092)], (.64, .202, .087))
    for i, z in enumerate((.029, .035, .106, .111)):
        r = .078+.022*(z-.010)/.114
        lathe("Slip_"+str(i), [(z, r), (z+.001, r+.001), (z+.0025, r+.001),
                              (z+.003, r+.0005)], slip)
    lathe("Band", [(.134, .108), (.135, .1086), (.149, .1086),
                   (.150, .108)], (.017, .164, .154))
    cylinder(stage, ROOT+"/Soil", (0., 0., SOIL-.004), .094, .008, (.051, .022, .013))


class Foliage:
    """One surface batch per material. Bake two deformation bases per vertex."""

    colors = dict(Stalk=(.12, .27, .042), Lime=(.099, .326, .037),
                  Pine=(.013, .127, .026), Laurel=(.033, .216, .037),
                  Scarlet=(.87, .021, .009), Gold=(1., .321, .007),
                  Rib=(.206, .38, .073))

    def __init__(self):
        self.layers = {k: [] for k in self.colors}
        self.plant()

    def append(self, layer, p, wrap=True, flex=0.):
        n, m = p.shape[:2]
        f = np.broadcast_to(flex, (n, m)).ravel()
        self.layers[layer].append((p.reshape(-1, 3), _grid(n, m, wrap), f))

    def tube(self, layer, spine, radius, sides=9, flex=0.):
        # All stalks have a nonzero vertical or lateral tangent.
        d = np.gradient(spine, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        guide = np.eye(3)[np.argmin(np.abs(d).max(axis=0))]
        u = np.cross(d, guide)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(d, u)
        angle = 2*np.pi*np.arange(sides)[None, :, None]/sides
        ring = np.cos(angle)*u[:, None] + np.sin(angle)*v[:, None]
        self.append(layer, spine[:, None] + np.asarray(radius).reshape(-1, 1, 1)*ring,
                    flex=flex)

    def leaf(self, root, angle, length, lift, layer, roll):
        u = np.array([np.cos(angle), np.sin(angle), 0.])
        z = np.array([0., 0., 1.])
        v = np.cross(z, u)*np.cos(roll) + z*np.sin(roll)
        t = np.linspace(0., 1., 15)[:, None]
        arc = np.sin(np.pi*t)
        mid = root + length*(t*u + (.24*arc + lift*t)*z)
        s = np.linspace(-1., 1., 7)[None, :, None]
        width = (.003 + .25*np.maximum(0., arc)**.8)*length*(1.2-.4*t)
        blade = mid[:, None] + width[:, None]*(s*v - .33*s**2*z)
        self.append(layer, blade, False, t*t)
        self.tube("Rib", mid, .0009-.0008*t, sides=5, flex=t*t)

    def fruit(self, anchor, length, sign, color):
        z = np.array([0., 0., 1.])
        side = np.array([sign, -.22, 0.])
        t = np.linspace(0., 1., 24)[:, None]
        cap = anchor + [.018*sign, -.019, -.012]
        stalk = anchor + (cap-anchor)*t + .014*np.sin(t*np.pi)*z
        self.tube("Stalk", stalk, .0028)
        curve = cap + length*(.28*np.sin(1.45*np.pi*t)*side - t*z)
        rad = np.interp(t, [0., .06, .14, .37, .7, .96, 1.],
                        [.03, .151, .18, .163, .091, .023, .001])
        self.tube(color, curve, length*rad, sides=20)
        self.tube("Stalk", curve[:3], length*np.array([.04, .136, .17]), sides=16)

    def plant(self):
        rng = np.random.default_rng(231)
        t = np.linspace(0., 1., 25)[:, None]
        trunk = np.column_stack((.009*np.sin(8*t), -.01*t, SOIL-.01+.411*t))
        self.tube("Stalk", trunk, .006-.0047*t)
        for i in range(9, 25, 2):
            self.leaf(trunk[i], 2.40*i, .111-.003*(i-9), (i-12)/30,
                      "Lime" if i > 18 else "Laurel", .4)
        # Separate silhouettes leave gaps for hanging fruit.
        for i, (x, y, z, joint) in enumerate([
            (-.15, .012, .368, 4), (.153, .008, .412, 5),
            (.038, .123, .501, 7), (-.086, -.067, .465, 9),
            (.066, -.074, .422, 8), (-.114, .068, .511, 10),
            (.121, .062, .512, 13),
        ]):
            branch = trunk[joint] + (np.array([x, y, z])-trunk[joint])*t
            branch[:, 2] -= .029*np.sin(t[:, 0]*np.pi)
            self.tube("Stalk", branch, .0034-.0022*t)
            for j, k in enumerate((12, 17, 21, 24)):
                a = np.arctan2(y, x) + (-1)**j*rng.uniform(.32, 1.78)
                self.leaf(branch[k], a, rng.uniform(.076, .115),
                          rng.uniform(-.48, .08)+.20*j,
                          ("Pine", "Laurel", "Lime")[(i+j)%3], rng.uniform(-.67, .67))
            if i != 2:
                self.fruit(branch[21], rng.uniform(.089, .116),
                           np.sign(x), "Gold" if i in (1, 5) else "Scarlet")

    def surfaces(self):
        for key, parts in self.layers.items():
            p, tri, flex = zip(*parts)
            offsets = np.cumsum([0]+[len(x) for x in p[:-1]])
            points = np.vstack(p)
            faces = np.vstack([f+i for f, i in zip(tri, offsets)])
            # First cantilever shape and its slope, with a separate petiole mode.
            h = np.maximum(0., (points[:, 2]-SOIL)/HEIGHT)
            stem = np.zeros_like(points)
            stem[:, 0] = .5*h*h*(3.-h)
            stem[:, 2] = -1.5*h*(2.-h)*points[:, 0]/HEIGHT
            leaf = np.zeros_like(points)
            leaf[:, 0] = np.concatenate(flex)
            leaf[:, 2] = -.85*leaf[:, 0]*np.tanh(12.*points[:, 0])
            yield key, points, faces, stem, leaf


class Pepper:
    def __init__(self, stage):
        from .parts import mesh
        _pot(stage)
        foliage = Foliage()
        self.bending = Bending()
        self.buffers = []
        self.kick = 0
        for name, p, tri, s, l in foliage.surfaces():
            g = mesh(stage, ROOT+"/"+name, p, tri, foliage.colors[name])
            self.buffers.append((g.GetPointsAttr(), p, s, l))

    def start(self):
        import omni.physics.tensors as tensors
        import omni.usd
        self.sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id(),
                                                  backend="physx")
        self.sim.set_subspace_roots("/")
        self.body = self.sim.create_rigid_body_view(ROOT)
        np.testing.assert_allclose(self.body.get_masses().ravel(), [MASS], rtol=1e-5)

    def before(self, t, dt):
        if self.kick < len(KICKS) and t >= KICKS[self.kick][0]-1e-8:
            # Instantaneous centre-of-mass impulse. PhysX resolves the entire slide.
            vel = self.body.get_velocities().copy()
            vel[0, 0] += KICKS[self.kick][1]
            self.body.set_velocities(vel, np.array([0], np.uint32))
            self.kick += 1

    def after(self, t, dt):
        from pxr import Vt
        self.bending.step(float(self.body.get_velocities()[0, 0]), dt)
        a, b = self.bending.q
        for attr, p, stem, leaf in self.buffers:
            attr.Set(Vt.Vec3fArray.FromNumpy((p + a*stem + b*leaf).astype(np.float32)))

    def sample(self):
        pos = self.body.get_transforms()[0]
        a, b = self.bending.q
        return dict(pot_x_m=float(pos[0]), pot_z_m=float(pos[2]),
                    pot_vx_mps=float(self.body.get_velocities()[0, 0]),
                    stem_m=float(a), leaf_m=float(b))


def build(stage):
    return Pepper(stage)


def validate(arrays):
    x, z, vx, stem, leaf = (np.asarray(arrays[k]) for k in
                            ("pot_x_m", "pot_z_m", "pot_vx_mps", "stem_m", "leaf_m"))
    if not np.isfinite([x, z, vx, stem, leaf]).all() or np.max(abs(z)) > .005:
        raise ValueError("Planter lost stable floor support")
    if vx.max() < .7 or vx.min() > -.7 or np.ptp(x) < .05 or abs(vx[-1]) > .01:
        raise ValueError("Expected two opposing impulses and a stop")
    if not (.022 < abs(stem).max() < .13 and .002 < abs(leaf).max() < .065):
        raise ValueError("Invalid bending amplitudes")
    if abs(stem[-1]) > .007 or abs(leaf[-1]) > .004:
        raise ValueError("Plant failed to settle")
    return dict(travel_mm=float(np.ptp(x)*1000), stem_peak_mm=float(abs(stem).max()*1000),
                leaf_peak_mm=float(abs(leaf).max()*1000), stem_end_mm=float(abs(stem[-1])*1000))
