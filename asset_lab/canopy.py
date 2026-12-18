"""Daybed and a one-way cloth contact experiment in metres.

The canopy uses a small NumPy position-based dynamics solver. Isaac Sim
hosts the scene and renders its updated USD mesh. The sphere's motion is
prescribed. Its contact projects nearby cloth vertices onto the surface.
"""
import numpy as np

EYE = (2.5, -4.95, 2.27)
TARGET = (0., 0., .78)
RADIUS = .185
SKIN = .005  # Collision shell around the visible sphere, for the coarse triangles.
DT = 1 / 120


def _ramp(t):
    u = np.clip(t, 0., 1.)
    return u*u*(3.-2.*u)


def probe(t):
    rise = _ramp((t-.25)/1.1) - _ramp((t-2.25)/.95)
    return np.array([-.30 + .64*_ramp((t-.9)/1.65), -.32, .95 + .74*rise])


def _norm(d):
    return np.sqrt(np.einsum('...i,...i->...', d, d))


class Canopy:
    """Pinned end rows, structural links, diagonal shear and two-hop bend."""

    def __init__(self):
        x, y = np.meshgrid(np.linspace(-1., 1., 37), np.linspace(-.72, .72, 27),
                           indexing='ij')
        z = 1.78 - .17*(1-x*x) + .016*np.cos(6*np.pi*y/.72)
        self.p = np.stack((x, y, z), axis=-1)
        self.v = np.zeros_like(self.p)
        inv = np.ones_like(x)
        inv[[0, -1]] = 0.
        self.links = []
        # Each batch is a matching, so corrections in a batch write to
        # disjoint vertices without a scatter operation.
        for axis, distance, diagonal, stiffness in (
            (0, 1, 0, 1.), (1, 1, 0, 1.), (0, 1, 1, .55),
            (0, 1, -1, .55), (0, 2, 0, .18), (1, 2, 0, .18),
        ):
            for offset in range(2*distance):
                a = [slice(None), slice(None)]
                b = a.copy()
                a[axis] = slice(offset, -distance, 2*distance)
                b[axis] = slice(offset+distance, None, 2*distance)
                if diagonal:
                    a[1], b[1] = (slice(None, -1), slice(1, None))[::diagonal]
                a, b = tuple(a), tuple(b)
                scale = stiffness / np.maximum(inv[a] + inv[b], 1.)
                self.links.append((self.p[a], self.p[b], _norm(self.p[b]-self.p[a]),
                                   (inv[a]*scale)[..., None], (inv[b]*scale)[..., None]))
        self.center = probe(0.)
        self.rest = self.p.copy()

    def step(self, t, dt):
        self._advance(t-dt/2, dt/2)
        self._advance(t, dt/2)

    def _advance(self, t, dt):
        self.center = probe(t)
        old = self.p.copy()
        self.v[1:-1, :, 2] -= 9.81*dt
        self.p += dt*self.v
        for _ in range(4):
            for a, b, rest, wa, wb in self.links:
                d = b-a
                correction = d * (1.-rest/np.maximum(_norm(d), 1.e-10))[..., None]
                a += correction*wa
                b -= correction*wb
            delta = self.p[1:-1] - self.center
            self.p[1:-1] += delta * np.maximum(
                RADIUS/np.maximum(_norm(delta), 1.e-10)-1., 0.)[..., None]
        self.v[:] = (self.p-old)*(np.exp(-3.8*dt)/dt)

    def settle(self):
        for _ in range(240):
            self.step(0., DT)
        self.rest = self.p.copy()

    def sample(self):
        gap = _norm(self.p-self.center).min()-RADIUS
        return dict(probe_z_m=float(self.center[2]), gap_mm=float(gap*1000),
                    lift_mm=float(np.max(self.p[..., 2]-self.rest[..., 2])*1000),
                    rms_mm=float(np.sqrt(np.mean(_norm(self.p-self.rest)**2))*1000),
                    max_strain=float(max(np.max(_norm(b-a)/rest-1.)
                                         for a, b, rest, _, _ in self.links[:4])))


def validate(arrays):
    gap, lift, rms, strain = (np.asarray(arrays[k]) for k in
                              ('gap_mm', 'lift_mm', 'rms_mm', 'max_strain'))
    contact = gap < .001
    if not (np.isfinite([gap, lift, rms, strain]).all()
            and np.min(gap) > -.001 and min(gap[0], gap[-1]) > 100
            and np.count_nonzero(contact) >= 30 and contact[np.argmax(lift)]
            and 250 < lift.max() < 450 and strain.max() < .15
            and rms.max() > 70 and rms[-1] < 5):
        raise ValueError("Expected contact, lift and recovery of the suspended textile")
    return dict(contact_frames=int(contact.sum()), peak_lift_mm=float(lift.max()),
                final_rms_mm=float(rms[-1]), peak_strain=float(strain.max()))


def _faces(nx, ny):
    ids = np.arange(nx*ny).reshape(nx, ny)
    a = ids[:-1, :-1].ravel()
    return np.vstack([np.column_stack(f) for f in
                      ((a, a+ny, a+ny+1), (a, a+ny+1, a+1))]).tolist()


def _pillow(center, size):
    # Soft, rounded superellipsoid covers.
    u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 41),
                       np.linspace(-np.pi/2, np.pi/2, 21), indexing='ij')
    d = np.stack((np.cos(u)*np.cos(v), np.sin(u)*np.cos(v), np.sin(v)), axis=-1)
    shell = np.sign(d)*np.abs(d)**.48
    return (shell.reshape(-1, 3)*size*.5 + center).tolist(), _faces(*u.shape)


def build(stage):
    from pxr import Gf, Vt
    from .parts import box, cylinder, sphere, mesh, xform

    cloth = Canopy()
    cloth.settle()
    root = "/World/Asset"
    xform(stage, root)
    oak, walnut, brass = (.42, .19, .078), (.17, .068, .03), (.82, .48, .15)
    teal, jade, linen = (.02, .235, .26), (.085, .47, .48), (.94, .845, .675)
    coral = (.94, .14, .045)

    def block(name, center, size, color):
        box(stage, root + "/" + name, center, size, color)

    for i, x in enumerate((-1., 1.)):
        for j, y in enumerate((-.72, .72)):
            pole = root + f"/Post{i}{j}"
            cylinder(stage, pole, (x, y, .91), .037, 1.82, oak)
            for k, z in enumerate((.045, .34, 1.78)):
                cylinder(stage, pole+f"Band{k}", (x, y, z), .042, .085, brass)
            sphere(stage, pole+"Cap", (x, y, 1.84), .05, walnut)
        cylinder(stage, root+f"/Support{i}", (x, 0, 1.78), .024, 1.44, brass, axis='Y')
    block("Base", (0, 0, .26), (2.025, 1.465, .16), walnut)
    block("Inlay", (0, 0, .315), (2.03, 1.47, .012), brass)
    block("Mattress", (0, 0, .424), (1.99, 1.406, .168), linen)
    block("Cover", (.20, 0, .528), (1.59, 1.42, .055), teal)
    block("Headrest", (-1., 0, .585), (.074, 1.38, .46), oak)
    block("Upholstery", (-.955, 0, .629), (.045, 1.26, .29), jade)
    for i, y in enumerate((-.33, .33)):
        mesh(stage, root+f"/Pillow{i}", *_pillow((-.74, y, .608), (.445, .602, .193)), linen)
    block("Throw", (.678, 0, .565), (.393, 1.43, .024), jade)
    for i, x in enumerate((.51, .551, .79, .841)):
        block(f"ThrowBorder{i}", (x, 0, .578), (.017, 1.432, .004), linen)

    # The probe is kinematic in the cloth solver alone.
    ball = sphere(stage, root+"/Probe", tuple(cloth.center), RADIUS-SKIN, coral)
    offset = ball.GetOrderedXformOps()[0]
    panels = []
    for i, (lo, hi, color) in enumerate((
        (0, 1, teal), (1, 2, linen), (2, 3, brass), (3, 23, jade),
        (23, 24, brass), (24, 25, linen), (25, 26, teal),
    )):
        panel = cloth.p[:, lo:hi+1]
        fabric = mesh(stage, root+f"/Canopy{i}", panel.reshape(-1, 3).tolist(),
                      _faces(*panel.shape[:2]), color)
        panels.append((fabric.GetPointsAttr(), panel))

    class Scene:
        @staticmethod
        def before(t, dt):
            cloth.step(t, dt)
            offset.Set(Gf.Vec3d(*map(float, cloth.center)))
            for points, panel in panels:
                points.Set(Vt.Vec3fArray.FromNumpy(panel.reshape(-1, 3).astype(np.float32)))

        @staticmethod
        def sample():
            return cloth.sample()

    return Scene()
