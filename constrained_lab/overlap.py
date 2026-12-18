"""Independent SAT audit for the full union of oriented box tiles.

A body-pair sample counts once if *any* tile pair requires over 5 mm of
translation to separate. The maximum single-tile penetration is a lower
bound on the translation needed to separate the two entire compounds.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, HEIGHT


HALF = np.array([CELL, CELL, HEIGHT], dtype=float)/2
DIAMETER2 = 4.*(HALF @ HALF)


def _depths(a, b, ca, cb):
    """Peak tile penetration per candidate pair. R stores local axes as columns."""
    # Each tile has the same orientation as its body. Only test centers whose
    # circumscribed balls overlap. Reuse 15 SAT directions across all tiles.
    delta = ca[:, :, None, :]-cb[:, None, :, :]
    idx, i, j = np.nonzero(np.einsum('...i,...i->...', delta, delta) < DIAMETER2)
    result = np.zeros(len(a))
    if not len(idx):
        return result
    aa, bb = a.swapaxes(-2, -1), b.swapaxes(-2, -1)
    edges = np.cross(aa[:, :, None], bb[:, None, :]).reshape(-1, 9, 3)
    axes = np.concatenate((aa, bb, edges), axis=1)
    length = np.linalg.norm(axes, axis=-1)
    good = length > 1.e-12
    axes /= np.where(good, length, 1.)[..., None]
    support = (np.abs(axes @ a)+np.abs(axes @ b)) @ HALF
    support[~good] = np.inf  # parallel edges contribute no separating direction
    projected = np.einsum('kij,kj->ki', axes[idx], delta[idx, i, j])
    depth = (support[idx]-np.abs(projected)).min(axis=1)
    np.maximum.at(result, idx, depth)
    return result


def measure(poses, layout, *, stride=10):
    """Audit [B,L,N,7] XYZ + XYZW predictions with L starting at 0.1 s.

    The default samples 1 s, 2 s, ... (indices 9,19,...). Use stride=1 for
    every 10 Hz frame. Pairs are unordered and the denominator includes all
    pairs discarded by conservative spatial culling.
    """
    x = np.asarray(poses)
    n = len(layout)
    if (not isinstance(stride, (int, np.integer)) or stride < 1 or n < 2 or x.ndim != 4
            or x.shape[-2:] != (n, 7) or x.shape[0] < 1 or x.shape[1] < stride):
        raise ValueError('Expected at least one sampled frame and two objects')
    x = np.asarray(x[:, stride-1::stride], dtype=float).reshape(-1, n, 7)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite sampled pose')
    rotation = Rotation.from_quat(x[..., 3:].reshape(-1, 4)).as_matrix().reshape(-1, n, 3, 3)
    centers, radii = [], []
    for i, shape in enumerate(layout):
        xy = np.asarray(shape, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
            raise ValueError('Expected finite local XY tile offsets')
        centers.append(x[:, i, None, :3]+xy @ rotation[:, i, :, :2].swapaxes(-2, -1))
        corners = np.abs(xy)+HALF[:2]
        radii.append(np.sqrt(np.max((corners**2).sum(-1))+HALF[2]**2))
    count, peak = 0, 0.
    for i in range(n):
        for j in range(i+1, n):
            d = x[:, i, :3]-x[:, j, :3]
            candidates = np.flatnonzero(np.sum(d*d, axis=-1) < (radii[i]+radii[j])**2)
            for start in range(0, len(candidates), 1024):
                k = candidates[start:start+1024]
                depth = _depths(rotation[k, i], rotation[k, j], centers[i][k], centers[j][k])
                count += int(np.count_nonzero(depth > .005+1.e-12))
                peak = max(peak, float(depth.max()))
    total = len(x)*n*(n-1)//2
    return dict(samples=len(x), stride=int(stride), pair_samples=total, overlapping_pairs=count,
                fraction_over_5mm=count/total, peak_mm=1000.*peak)
