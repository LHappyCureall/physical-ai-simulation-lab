"""Frozen measured-state diagnostics for V21–22. This is not a forecast evaluation.

Select the first two collision episodes per world and inspect the same
incoming physical states with multiple solver budgets. Archive properties
are used only in this diagnostic. No solved state feeds into another trial.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, HEIGHT
from unified_lab.shapes import catalog, offsets
from .contact import RADIUS, solve
from .model import DT, tiles


TABLE_MU = .32
OFFSETS = (-3, 0, 3)


def _sample(path):
    with np.load(path, allow_pickle=False) as z:
        hits = (z['pair'] > .001).any((-1, -2))
        indices, events = [], [0, 0]
        for world, row in enumerate(hits):
            ticks = np.flatnonzero(row)
            if len(ticks):
                starts = ticks[np.r_[True, np.diff(ticks) > 12]]
                for k, tick in enumerate(starts[:2]):
                    events[k] += 1
                    indices.extend((world, tick+j) for j in OFFSETS if 0 <= tick+j < len(row))
        if not indices:
            raise ValueError('No pair contacts in this split')
        w, t = np.asarray(indices).T
        s = z['state'][w, t].astype(float)
        ids, props = z['ids'][w], z['props'][w].astype(float)
    shapes = [offsets(shape) for shape in catalog()]
    xy = tiles(shapes)[ids].astype(float)
    count = np.array(list(map(len, shapes)))[ids]
    r = Rotation.from_quat(s[..., 3:7].reshape(-1, 4)).as_matrix().reshape(*ids.shape, 3, 3)
    v = s[..., 7:10].copy()
    v[..., 2] -= 9.81*DT
    return (s[..., :3], r, v, s[..., 10:13], xy, count, props[..., 0], props[..., 1]), events


def _geometry(p, r, xy, count):
    # Independent support and moment arms for the global momentum balance.
    n = p.shape[-2]
    vertical = r[..., 2, :]
    heights = (xy*vertical[..., None, :2]).sum(-1)
    heights[np.arange(xy.shape[-2]) >= count[..., None]] = np.inf
    selected = heights <= heights.min(-1, keepdims=True)+1.e-7
    center = (xy*selected[..., None]).sum(-2)/selected.sum(-1, keepdims=True)
    corner = -np.sign(vertical)*np.array([CELL, CELL, HEIGHT])/2.
    corner[..., :2] += center
    foot = np.einsum('...ij,...j->...i', r, corner)
    d = p[..., :, None, :]-p[..., None, :, :]
    dist = np.linalg.norm(d, axis=-1, keepdims=True)
    normal = np.where(dist > 1.e-6, d/np.maximum(dist, 1.e-6), [1., 0., 0.])
    lever = -.5*d
    i = np.arange(n)
    normal[:, i, i] = [0., 0., 1.]
    lever[:, i, i] = foot
    return normal, lever, p+foot


def _summary(x):
    return dict(mean=float(x.mean()), median=float(np.median(x)), p90=float(np.quantile(x, .9)),
                maximum=float(x.max()))


def _balance(p, v, omega, mass, vn, wn, data, ground_point):
    def peak(a):
        return float(np.linalg.norm(a, axis=-1).max())

    dp = mass[..., None]*(vn-v)
    dl = np.einsum('...ij,...j->...i', data['inertia'], wn-omega)
    i = np.arange(p.shape[1])
    ground = data['tangent_impulse'][:, i, i].copy()
    ground[..., 2] += data['normal_impulse'][:, i, i]
    return dict(body_linear_Ns=peak(dp-data['linear_impulse']),
                body_angular_Nms=peak(dl-data['angular_impulse']),
                total_linear_Ns=peak((dp-ground).sum(1)),
                total_angular_Nms=peak((np.cross(p, dp)+dl-np.cross(ground_point, ground)).sum(1)))


def _common(v, w, mu, normal, lever, data):
    # The solver's native fixed-point norm depends on Q. Use the SAME 0.05 kg
    # test step for every run, including the unpreconditioned ablation.
    point = v[:, :, None]+np.cross(w[:, :, None], lever)
    u = point-point.swapaxes(1, 2)
    i = np.arange(v.shape[1])
    u[:, i, i] = point[:, i, i]
    normal_speed = np.sum(u*normal, axis=-1)
    tangent = u-normal*normal_speed[..., None]
    jn, jt = data['normal_impulse'], data['tangent_impulse']
    target = np.maximum(jn-.05*(normal_speed+data['bias']), 0.)
    trial = jt-.05*tangent
    friction = .5*(mu[:, :, None]+mu[:, None, :])
    friction[:, i, i] = .5*(mu+TABLE_MU)
    scale = np.minimum(1., target*friction/np.maximum(np.linalg.norm(trial, axis=-1), 1.e-20))
    err = (jn-target)**2+np.sum((jt-trial*scale[..., None])**2, axis=-1)
    return np.sqrt((err*data['active']).sum((1, 2)))


def _controlled():
    # One pair in free space with a known inelastic impulse. No external torque.
    p = np.array([[[-RADIUS, 0., .24], [RADIUS, 0., .24]]])
    v = np.array([[[.2, 0., 0.], [-.2, 0., 0.]]])
    m = np.array([[.12, .18]])
    vn, wn, d = solve(p, np.tile(np.eye(3), (1, 2, 1, 1)), v, np.zeros_like(v),
                      np.zeros((2, 7, 2)), np.ones(2), m, np.zeros_like(m), stats=True)
    expected = float(.4/(1./m).sum())
    return dict(expected_Ns=expected, obtained_Ns=float(d['normal_impulse'][0, 0, 1]),
                speed_gap_m_s=float(abs(vn[0, 0, 0]-vn[0, 1, 0])), max_spin_rad_s=float(abs(wn).max()))


def _evaluate(path):
    args, events = _sample(path)
    p, r, v, w, xy, count, mass, mu = args
    normal, lever, ground_point = _geometry(p, r, xy, count)
    reports = {}
    for steps, scaled in [(0, True), (1, True), (2, True), (4, True), (8, True),
                          (16, True), (32, True), (2, False)]:
        vn, wn, stats = solve(*args, dt=DT, newton=steps, krylov=3, precondition=scaled,
                              stats=True, table_mu=TABLE_MU)
        residual = _common(vn, wn, mu, normal, lever, stats)
        if steps == 0:
            baseline = residual
            relevant = baseline > 1.e-5
        ratios = residual[relevant]/baseline[relevant]
        loaded = stats['normal_impulse'] > 1.e-7
        name = str(steps) if scaled else '2_unscaled'
        reports[name] = dict(
            newton=steps, krylov=3, precondition=scaled,
            common_residual_Ns=_summary(residual), native_residual_Ns=_summary(stats['residual']),
            relative_residual=_summary(ratios) if len(ratios) else None,
            unresolved=int((residual > 1.e-4).sum()),
            normal_velocity_residual_m_s=_summary(stats['normal_velocity_residual']),
            complementarity_J=_summary(stats['complementarity']),
            cone_violation_Ns=float(stats['cone_violation'].max()),
            pair_contacts=int(np.triu(loaded, 1).sum()), floor_contacts=int(np.trace(loaded, axis1=1, axis2=2).sum()),
            sticking=int(stats['sticking'].sum()), sliding=int(stats['sliding'].sum()),
            max_balance_error=_balance(p, v, w, mass, vn, wn, stats, ground_point))
    return dict(split=Path(path).stem, frames=len(p), objects=p.shape[1], first=events[0], second=events[1],
                offsets_ticks=list(OFFSETS), dt=DT, relative_samples=int(relevant.sum()), unresolved_threshold_Ns=1.e-4,
                inputs='Measured pose and twist, recorded mass and friction. Add gravity over dt only.',
                selection='Pair impulse >0.001 N s after 12 quiet ticks. First two events per world.',
                residual='Common 0.05 kg projected Signorini/Coulomb residual. Relative when initial >1e-5 N s.',
                deployment='2', methods=reports, controlled_pair=_controlled())


def evaluate(root):
    return _evaluate(Path(root)/'data/s21five.npz')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, allow_nan=False))
