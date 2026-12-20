"""V43 estimates the value of an extra RGB-D burst from a one-second preview.

Features depend on open-loop predictions at the latest common observation.
The orientation error labels for the two rates come from training worlds only.
"""
import numpy as np

from pose_lab.score import distance
from sequence_lab.long_cache import EXPERTS

PENALTY = 12.


def preview(physical):
    """One row per world-second. Omit the two bins preceding any optional reset."""
    a, b = [physical[f'{k}_1'] for k in EXPERTS]
    if (a.ndim != 4 or a.shape != b.shape or a.shape[0] != 8 or a.shape[-2:] != (5, 7)
            or not a.shape[1] or a.shape[1] % 10 or not np.isfinite((a, b)).all()):
        raise ValueError('Expected two complete 10 Hz trajectories')
    a, b = [x.reshape(8, -1, 10, 5, 7) for x in (a, b)]
    offset, mismatch = distance(a[:, :, 2:], b[:, :, 2:])

    def activity(path):
        position = path[..., :3]
        travel, spin = distance(path[:, :, 2:], path[:, :, 1:-1])
        change = 1000*np.linalg.norm(np.diff(position, 2, axis=2), axis=-1)
        # Sweep each relative center across adjacent poses to catch crossings.
        rel = position[..., None, :, :]-position[..., :, None, :]
        start = rel[:, :, 1:-1]
        delta = rel[:, :, 2:]-start
        when = np.clip(-(start*delta).sum(-1)/np.maximum((delta**2).sum(-1), 1.e-9), 0., 1.)
        d = np.linalg.norm(start+when[..., None]*delta, axis=-1)
        near = np.clip((.145-(d+np.eye(5)).min(-1))/.075, 0., 1.)
        wall = np.clip((abs(position[:, :, 2:, :, :2]).max(-1)-.26)/.075, 0., 1.)
        return travel, spin, change, near, wall

    motion, turn, bend, near, wall = [(x+y)*.5 for x, y in zip(activity(a), activity(b))]
    fields = [mismatch, offset, turn, motion, bend, near*motion, near*turn, wall*motion]
    stats = [np.log1p(pool(x, axis=(2, 3))) for x in fields for pool in (np.mean, np.max)]
    return np.stack(stats, axis=-1)


def target(slow, fast):
    """Robust signed angular benefit from 5 Hz versus 1 Hz, in degrees."""
    x = np.asarray(slow)-np.asarray(fast)
    if (slow.shape != fast.shape or x.ndim != 3 or x.shape[0] != 8 or x.shape[-1] != 5
            or x.shape[1] % 10 or not np.isfinite(x).all()):
        raise ValueError('Need matched orientation errors')
    return np.arcsinh(x.reshape(8, -1, 10, 5).mean((2, 3)))


def fit(cohorts):
    x = np.vstack([row['x'][row['enabled']] for row in cohorts])
    y = np.concatenate([target(row['slow'], row['fast'])[row['enabled']] for row in cohorts])
    if not np.isfinite(x).all() or not len(x):
        raise ValueError('No complete training rows')
    center, scale = x.mean(0), x.std(0).clip(.05)
    design = (x-center)/scale
    beta = np.linalg.solve(design.T@design+PENALTY*np.eye(x.shape[1]), design.T@(y-y.mean()))
    return dict(count=len(x), center=center.tolist(), scale=scale.tolist(), beta=beta.tolist(),
                intercept=float(y.mean()), penalty=PENALTY)


def score(model, x):
    return (x-model['center'])/model['scale']@model['beta']+model['intercept']
