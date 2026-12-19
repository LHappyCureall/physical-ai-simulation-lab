"""V39 action value and peak-displacement risk, NumPy-only for live deployment."""
import numpy as np

from reach_lab import value
from reach_lab.residual import wrap, yaw


BASE = value.INPUTS+1
WIDTHS = (BASE+12, 48, 32, 3)
BOUND = 1.25


def features(state, origin, goal, remaining, actions, forecasts, history):
    """Use one central forecast. All impulse information precedes this decision."""
    if remaining < 1:
        raise ValueError('Expected at least one stroke left')
    state, origin, actions, forecasts = map(np.asarray, (state, origin, actions, forecasts))
    x = value.features(state, origin, goal, min(2, remaining), actions, forecasts)
    n = len(x)
    initial = np.linalg.norm(state[1:, :2]-origin[1:, :2], axis=1).max()
    peak = initial
    impulse = moved = turned = 0.
    for before, _, after, force in history:
        impulse = float(force)
        peak = max(peak, np.linalg.norm(after[1:, :2]-origin[1:, :2], axis=1).max())
        moved = np.linalg.norm(after[1:, :2]-before[1:, :2], axis=1).max()
        turned = np.abs(wrap(yaw(after[1:])-yaw(before[1:]))).max()
    # Estimate whether the target passes close to either neighboring center.
    start = state[1:, :2]-state[0, :2]
    end = forecasts[:, 1:, :2]-forecasts[:, :1, :2]
    v = end-start
    t = np.clip(-(start*v).sum(-1)/np.maximum((v*v).sum(-1), 1.e-9), 0., 1.)
    nearest = np.linalg.norm(start+t[..., None]*v, axis=2)
    approach = np.linalg.norm(start, axis=1)-nearest
    near = nearest.min(1)
    spin = np.abs(wrap(yaw(forecasts)-yaw(state)))
    drift = np.linalg.norm(forecasts[:, 1:, :2]-origin[1:, :2], axis=-1).max(1)
    moved_now = np.linalg.norm(forecasts[:, 1:, :2]-state[1:, :2], axis=2).max(1)
    impact = np.clip(moved_now/.003+spin[:, 1:].max(1)/.1, 0., 1.)
    history_features = np.tile([remaining/4., impulse/.4, peak/.020, moved/.01, turned/.5], (n, 1))
    out = np.column_stack((x, history_features, (near-.070)/.020, approach.max(1)/.05,
                           spin[:, 1:].max(1)/.5, spin[:, 0]/.5, impact, t.max(1),
                           (drift-initial)/.01, (np.maximum(drift, initial)-.020)/.004))
    if out.shape != (n, WIDTHS[0]) or not np.isfinite(out).all():
        raise ValueError('Invalid action features')
    return np.clip(out, -3., 3.).astype(np.float32)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        w = dict(z)
    shapes = dict(calibration=(2,), events=())
    for i, (a, b) in enumerate(zip(WIDTHS, WIDTHS[1:])):
        shapes.update({f'w{i}': (b, a), f'b{i}': (b,)})
    if (set(w) != set(shapes) or any(w[k].shape != s or not np.isfinite(w[k]).all()
                                     for k, s in shapes.items())
            or w['calibration'][0] <= 0. or w['events'].item() not in (0, 1)):
        raise ValueError('Invalid horizon critic weights')
    return w


def prior(x):
    # Strong baseline from the forecast and the current measured endpoint.
    return np.maximum(x[:, 7], x[:, 35])*5.-5.


def predict(weights, x, calibrated=True):
    base = prior(x)
    if not weights['events']:
        x = x.copy()
        x[:, BASE:] = 0.
    for i in range(3):
        x = x @ weights[f'w{i}'].T+weights[f'b{i}']
        if i < 2:
            x = x/(1.+np.exp(-np.clip(x, -40., 40.)))
    q, residual, contact = x.astype(float).T
    risk = base+1.5*np.tanh(residual)
    if calibrated:
        a, b = weights['calibration']
        risk = a*risk+b
    sigmoid = lambda y: 1./(1.+np.exp(-np.clip(y, -40., 40.)))
    return q.clip(-BOUND, BOUND), sigmoid(risk), sigmoid(contact)


def infer(weights, state, origin, goal, remaining, queues, paths, history):
    """First action only. Return one value and next-stroke breach probability per queue."""
    u, p = np.asarray(queues), np.asarray(paths)
    if (u.ndim != 3 or u.shape[2] != 5 or not u.shape[1] or p.ndim != 5
            or not p.shape[1] or p.shape[0] != u.shape[0] or p.shape[2:] != (u.shape[1], 3, 7)):
        raise ValueError('Expected N queues and one or more matching material forecasts')
    x = features(state, origin, goal, remaining, u[:, 0], p[:, 0, 0], history)
    return predict(weights, x)[:2]
