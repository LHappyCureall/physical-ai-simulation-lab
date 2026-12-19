"""V40 physical outcomes and contact diagnostics, independent of candidate scores."""
from collections import Counter
from math import comb

import numpy as np

from pose_lab.arm_score import BOOTSTRAP, SEED, _pose_error


def measurements(z):
    """Measure each neighbor from its own settled center at tick zero.

    A breach anywhere in a stroke is irreversible under the primary criterion.
    Keep the endpoint rule for comparison with V38. Count contacts on the
    unique upper-triangle pairs, never the symmetric duplicate channels.
    """
    state, ticks = z['state'], z['ticks']
    xy = state[:, :, :2].astype(float)
    miss = 1000*np.linalg.norm(xy[ticks, 0]-z['goal'], axis=-1)
    drift = 1000*np.linalg.norm(xy[:, 1:]-xy[0, 1:], axis=-1)
    peak, endpoint = float(drift.max()), float(drift[ticks].max())
    failed = np.flatnonzero(drift.max(axis=1) > 20.)
    final = float(miss[-1])
    outcome = dict(final_mm=final, peak_mm=peak, max_endpoint_mm=endpoint,
                   success=final <= 10. and peak <= 20.,
                   endpoint_success=final <= 10. and endpoint <= 20.,
                   first_breach_tick=int(failed[0]) if len(failed) else None,
                   breach_ticks=len(failed), physics_ticks=len(state)-1)
    # Positive longitudinal errors overshoot. Positive transverse errors
    # fall to the left of the measured reset-to-goal line.
    axis = z['goal']-xy[0, 0]
    scale = np.linalg.norm(axis)
    if scale > 0:
        u, v = axis/scale
        along, across = np.array([[u, v], [-v, u]]) @ (xy[-1, 0]-z['goal'])
        outcome.update(longitudinal_mm=float(1000*along), transverse_mm=float(1000*across))
    else:
        outcome.update(longitudinal_mm=None, transverse_mm=None)
    active = z['contact'][:, [0, 0, 1], [1, 2, 2]] > 1.e-7
    onsets = active.copy()
    onsets[1:] &= ~active[:-1]
    strokes = []
    for k, (lo, hi) in enumerate(zip(ticks[:-1], ticks[1:])):
        interval = active[lo:hi]
        turn = _pose_error(state[lo, :, :7], state[hi, :, :7])[:, 1]
        strokes.append(dict(miss_mm=float(miss[k+1]), endpoint_mm=drift[hi].tolist(),
                            peak_mm=float(drift[lo:hi+1].max()),
                            cumulative_peak_mm=float(drift[:hi+1].max()),
                            target_turn_deg=float(turn[0]), neighbor_turn_deg=turn[1:].tolist(),
                            contact_onsets=int(onsets[lo:hi].sum()),
                            pair_contact=bool(interval.any()),
                            target_pair=bool(interval[:, :2].any()),
                            simultaneous=bool((interval.sum(axis=1) > 1).any())))
    return outcome, strokes


def forecast(predicted, actual):
    """SO(3) geodesic error is invariant to a quaternion sign change."""
    pose = np.asarray(predicted, dtype=float)
    if pose.shape != (3, 7) or not np.isfinite(pose).all():
        raise ValueError('Expected a finite first-step forecast of all three bodies')
    np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1., atol=1.e-5)
    error = 1000*np.linalg.norm(pose[:, :2]-actual[:, :2], axis=-1)
    xyz, angle = _pose_error(pose, actual[:, :7]).T
    return dict(target_error_mm=float(error[0]), neighbor_error_mm=float(error[1:].mean()),
                target_xyz_mm=float(xyz[0]), neighbor_xyz_mm=float(xyz[1:].mean()),
                target_error_deg=float(angle[0]), neighbor_error_deg=float(angle[1:].mean()))


def calibration(probabilities, labels):
    """Equal-width probability bins. A prediction of exactly one belongs in the last bin."""
    p, y = np.asarray(probabilities, dtype=float), np.asarray(labels, dtype=float)
    if (p.ndim != 1 or p.shape != y.shape or not ((0 <= p) & (p <= 1)).all()
            or not np.isin(y, [0., 1.]).all()):
        raise ValueError('Expected one probability in [0,1] per binary label')
    if len(p) == 0:
        return dict(n=0, breaches=0, brier=None, ece=None, bins=[])
    ids = np.minimum((p*10).astype(int), 9)
    bins, ece = [], 0.
    for i in np.unique(ids):
        use = ids == i
        confidence, rate = float(p[use].mean()), float(y[use].mean())
        bins.append(dict(bin=int(i), n=int(use.sum()), mean=confidence, rate=rate))
        ece += float(use.mean())*abs(confidence-rate)
    return dict(n=len(p), breaches=int(y.sum()), mean_probability=float(p.mean()),
                brier=float(np.mean((p-y)**2)), ece=ece, bins=bins)


def paired(rows, a, b):
    """Compare only matched layouts. Positive differences favor the second policy."""
    common = [r for r in rows if a in r and b in r]
    if not common:
        raise ValueError('No paired layouts')
    pairs = Counter((r[a]['success'], r[b]['success']) for r in common)
    gained, lost = pairs[False, True], pairs[True, False]
    n = gained + lost
    p = min(1., 2*sum(comb(n, i) for i in range(min(gained, lost)+1))/2**n)
    result = dict(layouts=len(common), gained=gained, lost=lost, both=pairs[True, True],
                  neither=pairs[False, False], exact_mcnemar_p=p)
    # Use one bootstrap index matrix for all metrics and preserve the paired resets.
    index = np.random.default_rng(SEED).integers(len(common), size=(BOOTSTRAP, len(common)))
    for key in ('success', 'final_mm', 'peak_mm', 'max_endpoint_mm'):
        delta = np.array([float(r[a][key])-float(r[b][key]) for r in common])
        if key == 'success':
            delta *= -1
        result[key] = dict(improvement=float(delta.mean()),
                           ci95=np.percentile(delta[index].mean(1), [2.5, 97.5]).tolist())
    return result
