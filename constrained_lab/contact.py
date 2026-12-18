"""Unilateral position correction at fixed orientation, in SI units.

For trial centers x and predicted centers p minimize
  E = 1/2 |x-p|_M² + 1/2 sum_a k_a [b_a - J_a x]_+² .
M repeats one mass on each axis. Plane constraints use exact oriented support.
A pair uses a 19 mm center sphere per object and a separating normal frozen
at p. These spheres approximate nearby bodies, particularly for concave shapes.
Each Newton step changes the active set A. The generalized Hessian
  H v = M v + J_A.T (k_A * (J_A v))
is positive definite. No dense 3N x 3N matrix is formed. Jacobi PCG solves
H dx = -grad E, with a fixed iteration budget for graph capture. Gradients
flow through the unrolled steps, supports, masses, stiffnesses and normals.
"""
import numpy as np

from pose_lab.geometry import CELL, FLOOR, HEIGHT
from pose_lab.physx import HALF


RADIUS = .019


def solve(p, R, tiles, mass, valid, stiffness=None, *, precondition=True, newton=2,
          krylov=3, pairs=True, stats=False, arena=True):
    """Return corrected [..., N, 3] centers, optionally with per-scene diagnostics.

    R maps local columns into the world. Tile offsets are [..., N, K, 2]
    with duplicates for padding. Set valid=0 for absent bodies. The final
    projection always enforces the floor and, in arena mode, four walls.
    """
    is_numpy = isinstance(p, np.ndarray)
    if is_numpy:
        xp = np
        cat = lambda xs: np.concatenate(xs, axis=-1)
        amin = lambda x: x.min(-2)
        amax = lambda x: x.max(-2)
        cast = lambda x: np.asarray(x, dtype=p.dtype)
    else:
        import torch as xp
        cat = lambda xs: xp.cat(xs, dim=-1)
        amin = lambda x: x.amin(-2)
        amax = lambda x: x.amax(-2)
        dtype = xp.float64 if p.dtype == xp.float64 else xp.float32
        cast = lambda x: x.to(dtype=dtype)
    out_dtype = p.dtype
    p, R, tiles, mass, valid = map(cast, (p, R, tiles, mass, valid))
    m = mass.clip(min=.001)[..., None]
    scale = valid if stiffness is None else valid*cast(stiffness).clip(min=.01)
    # Project each cell center and add the rotated cuboid half extent.
    c = tiles[..., :1]*R[..., None, :, 0]+tiles[..., 1:]*R[..., None, :, 1]
    extent = (CELL/2)*abs(R).sum(-1)+((HEIGHT-CELL)/2)*abs(R[..., 2])
    lower = extent-amin(c)
    lo_z = FLOOR+lower[..., 2:]
    if arena:
        lo_xy = lower[..., :2]-HALF
        hi_xy = HALF-extent[..., :2]-amax(c)[..., :2]

    def project(x):
        xy = x[..., :2]
        if arena:
            xy = xp.minimum(xp.maximum(xy, lo_xy), hi_xy)
        return cat((xy, xp.maximum(x[..., 2:], lo_z)))

    mask = valid[..., None] > 0
    wall_k = 6.*scale[..., None]
    if pairs:
        n = p.shape[-2]
        ids = xp.arange(n) if is_numpy else xp.arange(n, device=p.device)
        sign = cast((ids[:, None]-ids[None, :]).sign() if not is_numpy else np.sign(ids[:, None]-ids[None, :]))
        delta = p[..., :, None, :]-p[..., None, :, :]
        d2 = (delta*delta).sum(-1)
        # A fixed antisymmetric direction resolves exact coincident centers.
        zero = sign*0.
        fallback = xp.stack((sign, zero, zero), -1)
        normal = xp.where((d2 > 1.e-12)[..., None],
                          delta/xp.sqrt(d2.clip(min=1.e-12))[..., None], fallback)
        pair_k = ((scale[..., :, None]+scale[..., None, :]) *
                  valid[..., :, None]*valid[..., None, :]*abs(sign))

        def along(x):
            v = (normal*x[..., :, None, :]).sum(-1)
            return v+v.swapaxes(-1, -2)

        def scatter(x):
            return (normal*x[..., None]).sum(-2)

    def system(x):
        gap = project(x)-x
        rhs = wall_k*gap-m*(x-p)
        base = m+wall_k*(gap != 0)
        diag, weight = base, None
        if pairs:
            overlap = 2.*RADIUS-along(x)
            weight = pair_k*(overlap > 0)
            rhs = rhs+scatter(weight*overlap)
            if precondition:
                diag = base+scatter_diag(weight)
        return rhs, base, diag, weight

    def scatter_diag(weight):
        return (normal*normal*weight[..., None]).sum(-2)

    def dot(a, b):
        return (a*b).sum((-2, -1))[..., None, None]

    def length(a):
        if is_numpy:
            return np.linalg.norm(a, axis=(-2, -1))
        return xp.linalg.vector_norm(a, dim=(-2, -1))

    def penetration(x):
        def peak(a):
            return a.max((-2, -1)) if is_numpy else a.amax((-2, -1))
        wall = peak(abs(project(x)-x)*valid[..., None])
        if not pairs:
            return wall, wall*0.
        d = x[..., :, None, :]-x[..., None, :, :]
        dist = np.linalg.norm(d, axis=-1) if is_numpy else xp.linalg.vector_norm(d, dim=-1)
        return wall, peak((2.*RADIUS-dist).clip(min=0.)*(pair_k > 0))

    x = p
    if stats:
        wall0, pair0 = penetration(x)
        initial = rhs_norm = residual = length(system(x)[0])
    eps = 1.e-14 if (is_numpy and p.dtype == np.float32) or (not is_numpy and p.dtype == xp.float32) else 1.e-26
    for _ in range(newton):
        r, base, diag, weight = system(x)
        if stats:
            rhs_norm = length(r)
        z = r/diag if precondition else r
        direction, rz = z, dot(r, z)
        for j in range(krylov):
            h = base*direction
            if pairs:
                h = h+scatter(weight*along(direction))
            alpha = rz/dot(direction, h).clip(min=eps)
            x = x+alpha*direction
            if j+1 < krylov or stats:
                r = r-alpha*h
            if j+1 < krylov:
                z = r/diag if precondition else r
                next_rz = dot(r, z)
                direction = z+(next_rz/rz.clip(min=eps))*direction
                rz = next_rz
        if stats:
            residual = length(r)
    result = xp.where(mask, project(x), p)
    out = result.astype(out_dtype, copy=False) if is_numpy else result.to(dtype=out_dtype)
    if not stats:
        return out
    wall1, pair1 = penetration(result)
    return out, dict(initial_residual=initial, final_residual=length(system(x)[0]),
                     linear_rhs=rhs_norm, linear_residual=residual,
                     wall_before_m=wall0, wall_after_m=wall1,
                     pair_before_m=pair0, pair_after_m=pair1)
