"""V163. Compare one event-triggered restart to matched open-loop forecasts."""
import numpy as np

from anchor_lab.spin_timing import comparison
from . import spin


def first_restart(scores, threshold):
    """Only a decision after pushes 2, 3 or 4 can affect the final forecast."""
    values = np.asarray(scores)
    if (values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all()
            or np.any((values < 0.) | (values > 1.)) or not 0. < threshold < 1.):
        raise ValueError('Invalid pre-contact scores or threshold')
    alarms = values >= threshold
    return np.where(alarms.any(1), 1+alarms.argmax(1), 0)


def detection(target, scores, threshold):
    """Measure coverage of severe events separately from the fraction of requests."""
    alarms = scores >= threshold
    tp = int((target & alarms).sum())
    p, n = int(alarms.sum()), int(target.sum())
    return dict(windows=len(scores), observed=n, expected=float(scores.sum()),
                brier=float(np.mean((scores-target)**2)), requests=p, captured=tp,
                request_rate=float(alarms.mean()), recall=tp/n if n else None,
                precision=tp/p if p else None)


def adaptive(cases, draws, ids, errors, scores, threshold):
    """Select from the same recorded suffixes. Decisions never inspect forecast errors."""
    if not len(ids):
        return dict(layouts=0, rows=[])
    ids = np.asarray(ids, dtype=int)
    if (len(ids) != len(set(ids)) or (ids < 0).any() or (ids >= len(cases)).any()
            or errors.shape != (len(ids), 4) or scores.shape != (len(ids), 3)
            or not np.isfinite(errors).all() or np.any((errors < 0.) | (errors > 180.))):
        raise ValueError('Unmatched four-push layouts')
    starts = first_restart(scores, threshold)
    actual = errors[np.arange(len(ids)), starts]
    before = errors[:, 0]
    used = starts > 0
    # Control for both sensing budget and reset timing. Average over permutations
    # of the chosen starts within each scene, without selecting on endpoint error.
    split = np.array([cases[i]['split'] for i in ids])
    control = np.empty_like(actual, dtype=float)
    for name in np.unique(split):
        idx = split == name
        freq = np.bincount(starts[idx], minlength=4)/idx.sum()
        control[idx] = errors[idx]@freq
    rows = [dict(split=cases[i]['split'], case=cases[i]['case'], index=int(i),
                 scores=scores[j].tolist(), restart_after=int(starts[j]+1) if used[j] else None,
                 open_deg=float(before[j]), adaptive_deg=float(actual[j]),
                 matched_random_mean_deg=float(control[j]))
            for j, i in enumerate(ids)]
    return dict(layouts=len(ids), threshold=float(threshold), restarts=int(used.sum()),
                coverage=float(used.mean()), counts_by_start=np.bincount(starts, minlength=4).tolist(),
                open_vs_adaptive=comparison(ids, before, actual, draws),
                matched_random_vs_adaptive=comparison(ids, control, actual, draws),
                triggered_only=comparison(ids[used], before[used], actual[used], draws),
                below_ten=int((actual < 10.).sum()), severe=int((actual > spin.TAIL).sum()),
                improved=int((actual < before).sum()), worsened=int((actual > before).sum()), rows=rows)
