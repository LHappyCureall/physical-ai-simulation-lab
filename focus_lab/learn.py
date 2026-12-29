"""V130. Continue the early policy under both the V124 and V126 fee limits."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from descent_lab import learn as prior
from guard_lab import early
from object_lab.observations import digest

DEST = Path(__file__).resolve().parents[1] / 'reference/focus/learning'
MODEL = DEST / 'weights.npz'
LIMIT_MM = 2.


@lru_cache(maxsize=4)
def load(path=MODEL):
    with np.load(path, allow_pickle=False) as z:
        if (str(z['parent']) != digest(prior.MODEL) or float(z['limit_mm']) != LIMIT_MM
                or str(z['anchor']) != digest(early.MODEL)):
            raise ValueError('Changed parent or incompatible V130 fee bounds')
    return dict(parent=prior.load(), full=early._load(path))


def correction(old, parent, proposed):
    """All inputs are absolute fees in mm, output is relative to the V124 fee."""
    previous = np.clip(parent-old, -prior.LIMIT_MM, prior.LIMIT_MM)
    total = np.clip(proposed-old, -prior.LIMIT_MM, prior.LIMIT_MM)
    return previous, previous+np.clip(total-previous, -LIMIT_MM, LIMIT_MM)


def price(pool, net, state, origin, goal, remaining, mu, mode):
    """Attach the logged V126 baseline and a bounded change for each physical option."""
    if not pool or remaining not in (3, 4):
        return
    x = early.features(pool, state, origin, goal, remaining, mu)
    before = early.forward(net['parent'], x)
    after = before if mode == 'nolearn' else early.forward(net['full'], x)
    anchor = 1000.*np.array([f['early124']['fee_m'] for f in pool])
    orig, total = correction(anchor, 1000.*early.cost(before), 1000.*early.cost(after))
    for i, f in enumerate(pool):
        fee = float(total[i]*.001)
        p = {k:float(v[i]) for k, v in after.items()}
        f['learn128'] = dict(**p, fee_m=fee)
        f['learn130'] = dict(parent_fee_m=float(orig[i]*.001),
                             update_m=float((total[i]-orig[i])*.001))
        f['cost_m'] += fee
