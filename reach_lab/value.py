"""Causal features and bounded, NumPy-only V36 critic inference."""
import numpy as np


INPUTS = 42
WIDTHS = (INPUTS, 64, 48, 2)


def yaw(s):
    x, y, z, w = np.moveaxis(s[..., 3:7], -1, 0)
    return np.arctan2(2.*(x*y+z*w), 1.-2.*(y*y+z*z))


def features(observed, origin, goal, remaining, command, endpoint):
    """Features for a single decision. No second command, label or PhysX inputs."""
    obs, src, dest, action, step = map(np.asarray, (observed, origin, goal, command, endpoint))
    n = len(action)
    if (obs.shape != (3, 7) or src.shape != (3, 7) or dest.shape != (2,)
            or remaining not in (1, 2) or action.shape != (n, 5) or step.shape != (n, 3, 7)
            or not n or not all(np.isfinite(x).all() for x in (obs, src, dest, action, step))):
        raise ValueError('Expected finite pre-action poses and one forecast per action')
    start, reset = obs[:, :2], src[:, :2]
    target = start[0]
    end = step[:, :, :2]
    delta = end - start
    move = action[:, 2:4] - action[:, :2]
    offsets = np.linalg.norm(end[:, 1:] - reset[1:], axis=-1)
    drift = offsets.max(1)
    missed = np.linalg.norm(end[:, 0] - dest, axis=-1)
    initial = np.linalg.norm(start[1:] - reset[1:], axis=-1).max()
    angle = yaw(obs)
    change = yaw(step) - angle
    turn = np.arctan2(np.sin(change), np.cos(change))
    before = np.r_[float(remaining == 2), (dest - target)/.1, (start[1:] - target).ravel()/.1,
                   initial/.020, np.sin(angle), np.cos(angle)]
    x = np.column_stack((np.broadcast_to(before, (n, len(before))),
                         (action[:, :2] - target)/.1, move/.1, (action[:, 4] - .43)/.1,
                         delta.reshape(n, 6)/.05, turn, (end[:, 0] - dest)/.05,
                         offsets/.02, np.linalg.norm(end[:, 1:] - end[:, :1], axis=-1)/.1,
                         missed/.05, drift/.02, np.exp(-missed/.025),
                         (missed - .01)/.005, (drift - .02)/.005,
                         np.linalg.norm(move, axis=1)/.1,
                         np.linalg.norm(delta[:, 0], axis=1)/.05,
                         np.linalg.norm(delta[:, 1:], axis=2).max(1)/.02))
    if x.shape != (n, INPUTS):
        raise RuntimeError('Feature width mismatch')
    return np.clip(x, -3., 3.).astype(np.float32)


def load(path):
    with np.load(path, allow_pickle=False) as saved:
        w = dict(saved)
    expected = {'calibration': (2,)}
    for i, (a, b) in enumerate(zip(WIDTHS, WIDTHS[1:])):
        expected.update({f'w{i}': (b, a), f'b{i}': (b,)})
    if (set(w) != set(expected) or any(w[k].shape != shape or not np.isfinite(w[k]).all()
                                     for k, shape in expected.items()) or w['calibration'][0] <= 0.):
        raise ValueError('Invalid V36 critic weights')
    return w


def predict(w, x, calibrated=True):
    """Higher Q is better. Risk is next-step breach of the 20 mm neighbor limit."""
    for i in range(3):
        x = x @ w[f'w{i}'].T + w[f'b{i}']
        if i < 2:
            x = x / (1.+np.exp(-x.clip(-40., 40.)))
    q, logit = x.astype(float).T
    if calibrated:
        a, b = w['calibration']
        logit = a*logit+b
    return q.clip(-1.5, 1.), 1./(1.+np.exp(-logit.clip(-40., 40.)))


def infer(weights, observed, origin, goal, remaining, queues, paths):
    u, p = np.asarray(queues), np.asarray(paths)
    if (u.ndim != 3 or u.shape[2] != 5 or not u.shape[1] or p.ndim != 5
            or not p.shape[1] or p.shape[0] != u.shape[0] or p.shape[2:] != (u.shape[1], 3, 7)):
        raise ValueError('Expected action queues and material forecasts')
    x = features(observed, origin, goal, remaining, u[:, 0], p[:, 0, 0])
    return predict(weights, x)
