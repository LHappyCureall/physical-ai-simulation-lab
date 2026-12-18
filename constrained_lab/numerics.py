"""Compare small Krylov budgets on the *same* final Newton equations.

The trajectory solver stays matrix-free. This CPU audit reconstructs its
second active set and forms small dense matrices only to check spectra and
measure the true linear residual, before hard projection. No future poses,
ground-truth masses, contact labels or prediction errors enter the audit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from object_lab.model import CENTER, WIDTH, identify, pack
from pose_lab.geometry import CELL, HEIGHT, FLOOR
from pose_lab.physx import HALF
from unified_lab.shapes import catalog, offsets
from .contact import RADIUS, solve
from .model import forecast, load, orient, tiles


BUDGETS = (1, 2, 3, 5, 8)
MIN_RHS = 1.e-5


def _matvec(system, v):
    _, base, normal, weight = system
    along = (normal*v[..., :, None, :]).sum(-1)
    action = weight*(along+along.swapaxes(-1, -2))
    return base*v+(normal*action[..., None]).sum(-2)


def _cg(system, jacobi, steps, start=None):
    """Reproduce float32 iterate arithmetic, including the solver's division floor."""
    b, base, normal, weight = system
    diag = base+(normal*normal*weight[..., None]).sum(-2) if jacobi else 1.

    def dot(u, v):
        return (u*v).sum((-2, -1))[..., None, None]

    r = b
    z = r/diag
    dx = np.zeros_like(b) if start is None else start
    direction, rz = z, dot(r, z)
    for _ in range(steps):
        hd = _matvec(system, direction)
        alpha = rz/dot(direction, hd).clip(min=1.e-14)
        dx = dx+alpha*direction
        r = r-alpha*hd
        yield dx, np.linalg.norm(r, axis=(-2, -1))
        z = r/diag
        next_rz = dot(r, z)
        direction = z+(next_rz/rz.clip(min=1.e-14))*direction
        rz = next_rz


def _freeze(p, rot, shapes, mass, k):
    """Reconstruct Newton step one to expose the unclamped second system."""
    r = rot.astype(p.dtype)
    c = shapes[..., :1]*r[..., None, :, 0]+shapes[..., 1:]*r[..., None, :, 1]
    extent = (CELL/2)*abs(r).sum(-1)+((HEIGHT-CELL)/2)*abs(r[..., 2])
    lower = extent-c.min(-2)
    lower[..., :2] -= HALF
    lower[..., 2] += FLOOR
    upper = HALF-extent[..., :2]-c.max(-2)[..., :2]
    diff = p[..., :, None, :]-p[..., None, :, :]
    d2 = (diff*diff).sum(-1)
    idx = np.arange(p.shape[-2])
    sign = np.sign(idx[:, None]-idx[None, :]).astype(p.dtype)
    normal = np.where((d2 > 1.e-12)[..., None], diff/np.sqrt(d2.clip(min=1.e-12))[..., None],
                      np.stack((sign, sign*0., sign*0.), -1))
    edge = (k[..., :, None]+k[..., None, :])*abs(sign)
    wall = 6.*k[..., None]

    def assemble(x):
        projected = np.maximum(x, lower)
        projected[..., :2] = np.minimum(projected[..., :2], upper)
        gap = projected-x
        u = (normal*x[..., :, None, :]).sum(-1)
        overlap = 2.*RADIUS-(u+u.swapaxes(-1, -2))
        weight = edge*(overlap > 0)
        rhs = wall*gap-mass*(x-p)+(normal*(weight*overlap)[..., None]).sum(-2)
        return rhs, mass+wall*(gap != 0), normal, weight

    # Match additions to the original centers at each iteration, before rounding.
    for x, _ in _cg(assemble(p), True, 3, start=p):
        pass
    return assemble(x)


def _dense(system):
    """Independently assemble diag(base) + J.T @ W @ J for unordered edges."""
    _, base, normal, weight = system
    batch, n, _ = base.shape
    i, j = np.triu_indices(n, 1)
    rows = np.zeros((batch, len(i), n, 3), dtype=float)
    edge = np.arange(len(i))
    rows[:, edge, i] = normal[:, i, j]
    rows[:, edge, j] = -normal[:, i, j]
    rows = rows.reshape(batch, len(i), 3*n)
    h = rows.transpose(0, 2, 1) @ (weight[:, i, j, None]*rows)
    diag = np.arange(3*n)
    h[:, diag, diag] += base.reshape(batch, -1)
    return h


def _summary(x):
    return dict(median=float(np.median(x)), p90=float(np.quantile(x, .9)), mean=float(np.mean(x)))


def _spectrum(h):
    eigen = np.linalg.eigvalsh(h)
    if not np.isfinite(eigen).all() or eigen.min() <= 0:
        raise ValueError('Expected positive-definite contact systems')
    return dict(min_eigenvalue=float(eigen.min()), max_eigenvalue=float(eigen.max()),
                condition=_summary(eigen[:, -1]/eigen[:, 0]))


def _compare(system, reference):
    norms = np.linalg.norm(system[0], axis=(-2, -1))
    np.testing.assert_allclose(norms, reference['linear_rhs'], atol=3.e-7, rtol=2.e-4)
    active = (norms > MIN_RHS) & system[-1].any((-2, -1))
    count = int(active.sum())
    result = dict(frames=int(active.size), systems=count, min_rhs=MIN_RHS,
                  selection='Second Newton RHS norm > 1e-5 kg m and at least one active body pair.',
                  metric='Norm of b - H dx divided by norm of b before projection. Same H and b for all budgets.',
                  newton=2, default_krylov=3)
    if not count:
        return result
    selected = tuple(a[active] for a in system)
    h = _dense(selected)
    inv_sqrt = 1./np.sqrt(h.diagonal(axis1=1, axis2=2))
    scaled = inv_sqrt[:, :, None]*h*inv_sqrt[:, None, :]
    b = selected[0].reshape(count, -1).astype(float)
    rhs_norm = np.linalg.norm(b, axis=1)
    result.update(dimension=b.shape[1], rhs=_summary(rhs_norm), hessian=_spectrum(h),
                  jacobi_scaled=_spectrum(scaled), budgets={})
    plain = _cg(selected, False, max(BUDGETS))
    jacobi = _cg(selected, True, max(BUDGETS))
    for step, (cg, pcg) in enumerate(zip(plain, jacobi), 1):
        if step not in BUDGETS:
            continue
        if step == 3:
            np.testing.assert_allclose(pcg[1], reference['linear_residual'][active], atol=5.e-7, rtol=2.e-3)
        ratios = [np.linalg.norm(b-(h @ dx.reshape(count, -1, 1))[..., 0], axis=1)/rhs_norm
                  for dx, _ in (cg, pcg)]
        result['budgets'][str(step)] = dict(cg=_summary(ratios[0]), pcg=_summary(ratios[1]),
                                            pcg_lower=int((ratios[1] < ratios[0]).sum()))
    return result


def _evaluate(src, key, weights):
    probe = pack(src, key)['p'][:16]
    with np.load(src/f'{key}.npz', allow_pickle=False) as archive:
        initial = archive['state0'][:16]
        force = archive['force'][:16]
        ids = archive['ids'][:16]
    if len(initial) != 16 or not np.all(ids == ids[0]):
        raise ValueError('Expected sixteen worlds with a shared shape layout')
    layout = tuple(offsets(catalog()[i]) for i in ids[0])
    z = identify(probe, weights, len(layout))
    pred, extra = forecast(initial, force, layout, weights, z, stats=True)
    p, rot, k = extra['raw'][:, :, 0], orient(pred), extra['k']
    mass = CENTER[0]+WIDTH[0]*np.clip(z[:, None, :, 0], -1., 1.)
    shapes = tiles(layout)
    xyz, stats = solve(p, rot, shapes, mass, np.ones_like(mass), k, stats=True)
    np.testing.assert_allclose(xyz, pred[..., :3], atol=1.e-6)
    report = _compare(_freeze(p, rot, shapes, mass[..., None], k), stats)
    return dict(split=key, worlds=len(initial), objects=len(layout), **report)


def evaluate(root):
    root = Path(root)
    return _evaluate(root/'data', 'c19five', load(root/'model/weights.npz'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, allow_nan=False))
