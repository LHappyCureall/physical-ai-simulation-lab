"""Batched rigid impulse solve on predicted 6-DOF states (SI, world axes).

Each diagonal contact uses the exact lowest support of a compound on a
plane. Each strict upper-triangular entry approximates two bodies by 19 mm
center spheres and uses a shared contact point. No walls or gravity here.

With contact Jacobian G and generalized mass M, relative point velocities
are u = G q + A j, A = G M^{-1} G.T. In the contact frame set
    w = j - Q (u + b n)
    P(w) = [w_n]_+ n + project_disk(w_t, mu [w_n]_+).
At a root j=P(w), the normal law is Signorini and tangential impulse is
sticking or lies on the Coulomb circle opposite slip. A semismooth Newton
step uses J = I - D P (I - Q A). Fixed-budget CG solves the damped normal
equations through analytical J and J.T products. Inputs include gravity
and all other externally predicted changes in v and omega.
"""
import numpy as np

from pose_lab.geometry import CELL, HEIGHT, FLOOR


RADIUS = .019


def solve(p, R, v, omega, tiles, count, mass, mu, *, dt=.025, newton=2, krylov=3,
          friction=True, torque=True, pairs=True, precondition=True, stats=False, table_mu=None):
    """Return (v+, omega+) and optionally diagnostics. Local-to-world R.

    Tile centers are COM-relative; only the first count entries are real.
    Prefix axes broadcast over batches, future steps and hypotheses. Arrays
    are NumPy or torch. With table_mu set, combine the body and table
    friction by arithmetic mean, otherwise use mu directly for the plane.
    """
    numpy = isinstance(p, np.ndarray)
    if numpy:
        xp = np
        dtype = np.result_type(p.dtype, np.float32)
        cast = lambda a: np.asarray(a, dtype=dtype)
        seq = np.arange
        cross = np.cross
        minimum = lambda x: x.min(-1, keepdims=True)
    else:
        import torch as xp
        dtype = xp.float64 if p.dtype == xp.float64 else xp.float32
        cast = lambda a: a.to(dtype=dtype)
        seq = lambda k: xp.arange(k, device=p.device)
        cross = xp.linalg.cross
        minimum = lambda x: x.amin(-1, keepdim=True)
    n = p.shape[-2]
    p, R, v, omega, tiles, count, mass, mu = map(cast, (p, R, v, omega, tiles, count, mass, mu))
    mass = mass.clip(min=.001)
    mu = mu.clip(min=0.)
    eps = 1.e-14 if dtype == xp.float32 else 1.e-26

    def dot(x, y):
        return (x*y).sum(-1)[..., None]

    def swap(x):
        return x.swapaxes(-3, -2)

    def matvec(a, x):
        return (a*x[..., None, :]).sum(-1)

    real = seq(tiles.shape[-2]) < count[..., None]
    # Equal mass per voxel. Cuboid moments plus all parallel-axis terms.
    x, y = tiles[..., 0], tiles[..., 1]
    weights = cast(real)/count[..., None].clip(min=1.)
    xx, yy, xy = ((weights*t).sum(-1) for t in (x*x, y*y, x*y))
    side = (CELL**2+HEIGHT**2)/12.
    a, b, c, d = mass*(side+yy), mass*(side+xx), -mass*xy, mass*(CELL**2/6.+xx+yy)
    det = (a*b-c*c).clip(min=1.e-20)
    u0, u1, u2 = R[..., 0], R[..., 1], R[..., 2]

    def world(xx, yy, xy, zz):
        first = xx[..., None]*u0+xy[..., None]*u1
        second = xy[..., None]*u0+yy[..., None]*u1
        return (first[..., None]*u0[..., None, :]+second[..., None]*u1[..., None, :]
                +(zz[..., None]*u2)[..., None]*u2[..., None, :])

    inverse = world(b/det, a/det, -c/det, 1./d)

    # Average tied supporting corners on a horizontal face or edge.
    rz = R[..., 2, :]
    elevation = (tiles*rz[..., None, :2]).sum(-1)
    bottom = minimum(elevation+cast(~real))
    hit = cast(real & (elevation <= bottom+1.e-7))
    support = (tiles*hit[..., None]).sum(-2)/hit.sum(-1)[..., None].clip(min=1.)
    tip = xp.stack((support[..., 0], support[..., 1], support[..., 0]*0.), -1)
    half = xp.stack((support[..., 0]*0.+CELL/2, support[..., 0]*0.+CELL/2,
                     support[..., 0]*0.+HEIGHT/2), -1)
    foot = matvec(R, tip-half*xp.sign(rz))
    ids = seq(n)
    diag = (ids[:, None] == ids[None, :])[..., None]
    upper = (ids[:, None] < ids[None, :])[..., None]
    delta = p[..., :, None, :]-p[..., None, :, :]
    d2 = dot(delta, delta)
    dist = xp.sqrt(d2.clip(min=1.e-12))
    zero = delta[..., 0]*0.
    up = xp.stack((zero, zero, zero+1.), -1)
    axis = xp.stack((zero+1., zero, zero), -1)
    normal = xp.where(diag, up, xp.where(d2 > 1.e-12, delta/dist, axis))
    lever = xp.where(diag, foot[..., :, None, :], -.5*delta)
    gap = xp.where(diag, (p[..., 2]+foot[..., 2]-FLOOR)[..., None, None], dist-2.*RADIUS)
    # Predictive gap for approaching bodies; capped 20% Baumgarte recovery.
    bias = xp.where(gap > 0., gap/dt, (.2/dt)*gap).clip(min=-.25)
    coefficient = .5*(mu[..., :, None]+mu[..., None, :])[..., None] if friction else zero[..., None]

    if friction and table_mu is not None:
        coefficient = xp.where(diag, .5*(mu+table_mu)[..., None, None], coefficient)

    def relative(linear, angular):
        point = linear[..., :, None, :]
        if torque:
            point = point+cross(angular[..., :, None, :], lever)
        return point-(~diag)*swap(point+zero[..., None])

    def distribute(j):
        local = j-(~diag)*swap(j)
        linear = local.sum(-2)
        angular = cross(lever, local).sum(-2) if torque else linear*0.
        return linear, angular

    def mobility(j):
        force, moment = distribute(j)
        return relative(force/mass[..., None], matvec(inverse, moment))

    incoming = relative(v, omega)
    candidate = (diag | upper) if pairs else diag
    active = candidate & ((gap <= .0005) | ((gap < .03) & (dot(incoming, normal)+bias < 0.)))
    if precondition:
        # Diagonal normal and mean tangential mobility of each 3x3 contact block.
        inv_mass = 1./mass[..., None, None]
        if torque:
            inv = inverse[..., :, None, :, :]
            rn = cross(lever, normal)
            normal_part = inv_mass+dot(rn, matvec(inv, rn))
            trace = (inverse[..., 0, 0]+inverse[..., 1, 1]+inverse[..., 2, 2])[..., None, None]
            total = 3.*inv_mass+trace*dot(lever, lever)-dot(lever, matvec(inv, lever))
            tangent_part = .5*(total-normal_part)
        else:
            normal_part = tangent_part = inv_mass+zero[..., None]
        rho_n = 1./(normal_part+(~diag)*swap(normal_part)).clip(min=1.e-5)
        rho_t = 1./(tangent_part+(~diag)*swap(tangent_part)).clip(min=1.e-5)
    else:
        rho_n = rho_t = .05

    def scale(x):
        return rho_t*x+(rho_n-rho_t)*normal*dot(normal, x)

    def project(w):
        depth = dot(w, normal)
        load = depth.clip(min=0.)*active
        tangent = w-depth*normal
        speed = xp.sqrt(dot(tangent, tangent).clip(min=eps))
        radius = coefficient*load
        ratio = (radius/speed).clip(max=1.)
        return normal*load+ratio*tangent, (depth, tangent, speed, radius, ratio)

    def inner(a, b):
        return (a*b).sum((-3, -2, -1))[..., None, None, None]

    free = incoming+bias*normal
    j = normal*0.
    for step in range(newton):
        point = free if step == 0 else free+mobility(j)
        target, pieces = project(j-scale(point))
        depth, tangent, speed, radius, ratio = pieces
        slide = (speed > radius)*tangent/speed
        on = active & (depth > 0.)
        tilted = normal+coefficient*slide

        def derivative(x, transpose=False):
            # DP: normal activation; identity inside the disk; radial
            # normalization and the load-dependent disk radius outside.
            tangential = ratio*(x-normal*dot(normal, x)-slide*dot(slide, x))
            if transpose:
                return tangential+on*normal*dot(tilted, x)
            return tangential+on*tilted*dot(normal, x)

        def jac(x):
            return x-derivative(x-scale(mobility(x)))

        def adj(x):
            y = derivative(x, True)
            return active*(x-y+mobility(scale(y)))

        r = adj(target-j)
        direction, rr = r, inner(r, r)
        update = j*0.
        for k in range(krylov):
            h = adj(jac(direction))+1.e-5*direction
            alpha = rr/inner(direction, h).clip(min=eps)
            update = update+alpha*direction
            if k+1 < krylov:
                r = r-alpha*h
                next_rr = inner(r, r)
                direction = r+(next_rr/rr.clip(min=eps))*direction
                rr = next_rr
        j = project(j+update)[0]

    linear, angular = distribute(j)
    vn = v+linear/mass[..., None]
    wn = omega+matvec(inverse, angular)
    if not stats:
        return vn, wn

    def norm(x):
        if numpy:
            return np.sqrt(inner(x, x))[..., 0, 0, 0]
        return xp.linalg.vector_norm(x, dim=(-3, -2, -1))

    def peak(x):
        return x.max((-3, -2, -1)) if numpy else x.amax((-3, -2, -1))

    post = relative(vn, wn)
    velocity = dot(post, normal)+bias
    target, parts = project(j-scale(post+bias*normal))
    load = dot(j, normal)
    tangent = j-normal*load
    magnitude = (np.linalg.norm(tangent, axis=-1) if numpy else xp.linalg.vector_norm(tangent, dim=-1))[..., None]
    loaded = active & (load > 1.e-7)
    sliding = loaded & (parts[2] > parts[3])
    diagnostics = dict(initial_residual=norm(project(-scale(free))[0]), residual=norm(j-target),
        normal_velocity_residual=peak(active*(-velocity).clip(min=0.)),
        cone_violation=peak((magnitude-coefficient*load).clip(min=0.)),
        complementarity=peak(active*abs(load*velocity)),
        min_normal_velocity=-peak(-(active*velocity)), contacts=loaded.sum((-3, -2, -1)),
        sticking=(loaded & ~sliding).sum((-3, -2, -1)), sliding=sliding.sum((-3, -2, -1)),
        active=active[..., 0], normal_impulse=load[..., 0], tangent_impulse=tangent,
        normal_velocity=velocity[..., 0], bias=bias[..., 0], linear_impulse=linear,
        angular_impulse=angular, inertia=world(a, b, c, d))
    return vn, wn, diagnostics
