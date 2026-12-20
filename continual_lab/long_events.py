"""Event targets and ranking controls for the V50 free-body forecast."""
import numpy as np

from object_lab.diagnostics import paired
from recursive_lab.pack import load
from sequence_lab.long_cache import SOURCE
from .long_train import TRAIN, weak_contacts


def labels(pair):
    """Exact 120 Hz pair impulses are used only when scoring archived trajectories."""
    if (pair.ndim != 4 or pair.shape[-2] != pair.shape[-1] or pair.shape[1] % 12
            or not np.isfinite(pair).all() or not np.array_equal(pair.swapaxes(-2, -1), pair)):
        raise ValueError('Expected full symmetric 120 Hz pair records')
    worlds, ticks, n, _ = pair.shape
    return (pair > .001).any(-1).reshape(worlds, ticks//12, 12, n).any(2)


def clock(ticks):
    """Separate the initial tumble, then use the nine-bin command cycle."""
    i = np.arange(ticks)
    return np.where(i < 10, i, 10+(i-10) % 9)


def controls():
    data = load(SOURCE, TRAIN[0])
    y = weak_contacts(data['pair'], data['state']).numpy()
    phase = clock(y.shape[1])
    rates = [float(y[:, phase == i].mean()) for i in range(19)]
    return dict(key=TRAIN[0], frequency=float(y.mean()), phase=rates, positives=int(y.sum()), size=y.size)


def average_precision(y, score):
    """Area under the stepwise precision-recall curve, with ties grouped."""
    if not y.any():
        raise ValueError('Average precision is undefined without any positives')
    order = np.argsort(-score, kind='stable')
    last = np.flatnonzero(np.r_[np.diff(score[order]) != 0., True])
    positive = y[order].cumsum()[last]
    precision = positive/(last+1.)
    return float(np.dot(precision, np.diff(np.r_[0, positive]))/positive[-1])


def measure(events, prediction):
    if (events.shape != prediction.shape or events.dtype != bool or not np.isfinite(prediction).all()
            or prediction.min() < 0. or prediction.max() > 1.):
        raise ValueError('Missing or invalid contact probabilities')
    result = []
    for y, p in zip(events, prediction):
        y, p = y.ravel(), p.ravel()
        result.append((average_precision(y, p), np.square(p-y).mean(), p.mean(),
                       np.where(y, -np.log(p.clip(1.e-8)), -np.log((1.-p).clip(1.e-8))).mean()))
    keys = ('average_precision', 'brier', 'predicted_fraction', 'log_loss')
    return {k: v.tolist() for k, v in zip(keys, np.asarray(result).T)}


def evaluate(pair, predictions, control):
    y = labels(pair)
    phase = np.asarray(control['phase'])[clock(y.shape[1])]
    estimates = dict(constant=np.full(y.shape, control['frequency']),
                     cycle=np.broadcast_to(phase[None, :, None], y.shape), **predictions)
    result = {}
    for key, start in (('all', 0), ('after_one', 10)):
        target = y[:, start:]
        rows = {k: measure(target, v[:, start:]) for k, v in estimates.items()}
        effects = {}
        for label in ('constant', 'cycle'):
            effects[label] = dict(ap_gain=paired(rows['event']['average_precision'],
                                                 rows[label]['average_precision']),
                                  brier_reduction=paired(rows[label]['brier'], rows['event']['brier']))
        result[key] = dict(positive=target.sum((1, 2)).tolist(), size=int(target.size), per_world=rows,
                           means={k: {f: float(np.mean(v)) for f, v in stats.items()}
                                  for k, stats in rows.items()}, effects=effects)
    return result
