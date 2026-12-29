"""V126. Bounded policy correction from executed early actions, in metres."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from guard_lab import early
from object_lab.observations import digest


DEST = Path(__file__).resolve().parents[1]/'reference/descent/learning'
MODEL = DEST/'weights.npz'
LIMIT_MM = 4.


@lru_cache(maxsize=4)
def load(path=MODEL):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(early.MODEL) or float(z['limit_mm'])!=LIMIT_MM:
            raise ValueError('Changed V124 actor or incompatible policy bound')
    return early._load(path)


def shift_mm(pred,baseline_mm):
    """Replace only the early cost, with a trust region around the frozen controller."""
    return np.clip(1000.*early.cost(pred)-baseline_mm,-LIMIT_MM,LIMIT_MM)


def price(pool,net,state,origin,goal,remaining,mu,mode):
    if not pool or remaining not in (3,4):
        return
    pred = early.predict(net,pool,state,origin,goal,remaining,mu)
    old = np.array([candidate['early124']['fee_m'] for candidate in pool])*1000.
    shift = shift_mm(pred,old)
    for i,candidate in enumerate(pool):
        fee = 0. if mode=='nolearn' else .001*float(shift[i])
        values = {key:float(value[i]) for key,value in pred.items()}
        candidate['learn128'] = dict(**values,fee_m=fee)
        candidate['cost_m'] += fee
