"""V42 paired inference, endpoint diagnostics and timing, in physical units."""
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from horizon_lab.score_metrics import measurements, forecast
from pose_lab.arm_score import BOOTSTRAP, SEED
from sequence_lab.score import _times


def timing(values):
    """The 150 ms target is strict, including when a measured call equals it."""
    t = np.asarray(values, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or (t <= 0.).any():
        raise ValueError('Invalid decision wall time')
    result = _times(t)
    result.update(under_150_ms=int((t < 150.).sum()), at_least_150_ms=int((t >= 150.).sum()),
                  p95_under_150_ms=result['p95_ms'] < 150. if len(t) else None)
    return result


def _yaw(p):
    x, y, z, w = np.asarray(p)[..., 3:7].T
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def step_error(predicted, actual, transverse):
    """Compare initial prediction with executed endpoint, including servo changes."""
    result = forecast(predicted, actual)
    delta = _yaw(predicted)-_yaw(actual)
    angle = np.abs(np.degrees(np.arctan2(np.sin(delta), np.cos(delta))))
    lateral = 1000*(predicted[0, :2]-actual[0, :2]) @ transverse
    return dict(**result, target_yaw_deg=float(angle[0]), neighbor_yaw_deg=float(angle[1:].mean()),
                transverse_error_mm=float(abs(lateral)))


def outcome(z):
    """Keep V40's all-tick criterion. Describe reacquisition from settled poses."""
    row, strokes = measurements(z)
    axis = z['goal']-z['state'][0, 0, :2].astype(float)
    if np.linalg.norm(axis) < 1.e-6:
        raise ValueError('Cannot define a transverse axis for this reset')
    transverse = np.array([-axis[1], axis[0]])/np.linalg.norm(axis)
    for stroke, tick in zip(strokes, z['ticks'][1:]):
        error = z['state'][tick, 0, :2]-z['goal']
        stroke['transverse_mm'] = float(1000*error @ transverse)
    row.update(abs_transverse_mm=abs(row['transverse_mm']),
               abs_longitudinal_mm=abs(row['longitudinal_mm']),
               left_goal=any(s['miss_mm'] <= 10. for s in strokes[:-1]) and row['final_mm'] > 10.,
               near_miss=10. < row['final_mm'] <= 20.)
    return row, strokes, transverse


def indices(cases):
    """Resample complete layouts within each friction group, preserving allocation."""
    rng = np.random.default_rng(SEED)
    levels = np.array([r['split'] for r in cases])
    groups = [np.flatnonzero(levels == split) for split in sorted(set(levels))]
    return np.concatenate([rng.choice(g, size=(BOOTSTRAP, len(g))) for g in groups], axis=1)


def latency_interval(rows, index):
    """Bootstrap a pooled p95 by layout. Preserve variable numbers of searches."""
    groups = [[s['planning_ms'] for s in r['searches']] for r in rows]
    if any(not g for g in groups):
        # Resampling layouts with no searches at all can leave p95 undefined.
        return None
    t = np.full((len(rows), max(map(len, groups))), np.nan)
    for i, values in enumerate(groups):
        t[i, :len(values)] = values
    sorted_t = np.sort(t[index].reshape(len(index), -1), axis=1)
    at = .95*(np.isfinite(sorted_t).sum(1)-1)
    row = np.arange(len(index))
    lower, upper = sorted_t[row, np.floor(at).astype(int)], sorted_t[row, np.ceil(at).astype(int)]
    p95 = lower+(at % 1.)*(upper-lower)
    return np.percentile(p95, [2.5, 97.5]).tolist()


def paired(cases, a, b, index=None):
    """Use common stratified draws for paired differences. Positive favors b."""
    if not cases or any(a not in c or b not in c for c in cases):
        raise ValueError('Need every policy on every paired reset')
    ids = {(r['split'], r['case']) for r in cases}
    if len(ids) != len(cases):
        raise ValueError('Duplicate reset in paired study')
    if index is None:
        index = indices(cases)
    tally = Counter((c[a]['success'], c[b]['success']) for c in cases)
    gained, lost = tally[False, True], tally[True, False]
    p = binomtest(gained, gained+lost, p=.5).pvalue if gained+lost else 1.
    result = dict(layouts=len(cases), gained=gained, lost=lost, both=tally[True, True],
                  neither=tally[False, False], exact_mcnemar_p=float(p))
    for metric in ('success', 'final_mm', 'peak_mm', 'abs_transverse_mm', 'abs_longitudinal_mm',
                   'breach', 'target_hit'):
        def value(r):
            if metric == 'breach':
                return float(r['peak_mm'] > 20.)
            if metric == 'target_hit':
                return float(r['final_mm'] <= 10.)
            return float(r[metric])
        delta = np.array([value(c[a])-value(c[b]) for c in cases])
        if metric in ('success', 'target_hit'):
            delta *= -1
        result[metric] = dict(improvement=float(delta.mean()),
                              ci95=np.percentile(delta[index].mean(1), [2.5, 97.5]).tolist())
    return result
