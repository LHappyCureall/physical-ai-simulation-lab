"""V62–63 joint return, policy and terminal reachability inference."""
from pathlib import Path

import numpy as np

from budget_lab.learn import HIDDEN, WIDTH, features, forward

ROOT = Path(__file__).resolve().parents[1]/'reference/clearance'
SHAPES = dict(w=(WIDTH, HIDDEN), b=(HIDDEN,), v=(HIDDEN, 3), c=(3,))


def sigmoid(raw):
    return np.exp(-np.logaddexp(0., -raw))


def predict(net, x):
    out = forward(net, x)[1]
    out[:, 2] = sigmoid(out[:, 2])
    return out


def infer(net, observed, origin, goal, remaining, pool):
    """Discounted return, first-command policy logit and probability of a joint pass."""
    return predict(net, features(observed, origin, goal, remaining, pool))


def load(path):
    path = Path(path)
    if path.is_dir():
        path /= 'weights.npz'
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(SHAPES):
            raise ValueError('Expected the three-head clearance checkpoint')
        net = {k: z[k] for k in SHAPES}
    for k, v in net.items():
        if v.shape != SHAPES[k] or v.dtype.kind != 'f' or not np.isfinite(v).all():
            raise ValueError('Invalid network parameter '+k)
        v.flags.writeable = False
    return net
