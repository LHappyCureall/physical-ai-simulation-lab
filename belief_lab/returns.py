"""V152. Matched policy gradients and a conservative continuation-value correction."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from phase_lab import safe
from repeat_lab import credit

ROOT = Path(__file__).resolve().parents[1]/'reference/belief/returns'
WEIGHTS = ROOT/'weights.npz'
D = credit.N+8


def design(x):
    a = credit.design(x)
    # Projected residuals in the reset-to-goal frame. Signed progress and side
    # magnitude separate a short push from one that crosses the center line.
    forward,side,_,_,gain,back,left = x[:,58:].T
    u = np.tanh(forward/.025)
    v = np.tanh(abs(side)/.015)
    prior = np.tanh(abs(left)/.015)
    progress = np.tanh(gain/.04)
    return np.column_stack((a,u,v,progress,v*prior,u*a[:,2],progress*a[:,1],
                            np.tanh(side*left/.0003),np.tanh((forward-back)/.05)))


def values(net,x,rows):
    features = design(x)
    if len(rows)!=len(x):
        raise ValueError('Unmatched rows')
    adv = features@net['critic']
    actor = features@net['actor']
    group = np.array([r['target'] for r in rows],dtype=bool)
    eligible = group & (x[:,0]==4)
    adjustments = np.zeros(len(x))
    if group.any():
        adjustments[group] = adv[group]-np.mean(adv[group])
    if eligible.any():
        adjustments[eligible] += actor[eligible]-np.mean(actor[eligible])
    for i,r in enumerate(rows):
        old = {k:r[k] for k in ('gain','prob','dual')}
        gain = float(np.clip(r['gain']+.30*np.tanh(adjustments[i]),-1.,1.))
        r.update(prior=old,gain=gain,branch=dict(value=float(adv[i]),logit=float(actor[i]),
                                               actor=bool(eligible[i]),change=gain-old['gain']))
    return rows


def predict(cache,*args):
    if not args[-1]:
        return []
    x = safe.features(*args)
    baseline = credit.values(cache['credit148'],cache['utility143'],x)
    return values(cache['branch152'],x,baseline)


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as z:
        net = dict(z)
    if set(net)!={'actor','critic'} or any(v.shape!=(D,) or not np.isfinite(v).all() for v in net.values()):
        raise ValueError('Invalid branch policy')
    for v in net.values():
        v.flags.writeable = False
    return net
