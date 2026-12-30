"""V148. Bounded policy improvement from executed multi-step continuations."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from brake_lab import utility
from phase_lab import safe

ROOT = Path(__file__).resolve().parents[1]/'reference/repeat/credit'
MODEL = ROOT/'weights.npz'
LIMIT = .24
N = 17


def design(x):
    """Command in its contact frame, as available before the approach."""
    if x.ndim!=2 or x.shape[1]!=65 or not np.isfinite(x).all():
        raise ValueError('Invalid decision features')
    # Clamp the extrapolation of oblique and grazing contacts. Products involving
    # side and lever are invariant under a mirror reflection of the scene.
    left = (x[:,0]-2.5)/1.5
    reach = np.tanh((x[:,26]-.045)/.045)
    friction = np.tanh((x[:,1]-.33)/.12)
    travel = np.tanh((x[:,29]-x[:,33]-x[:,26])/.020)
    lever = np.tanh(x[:,34]/.015)
    side = np.tanh((x[:,40]-x[:,34])/.018)
    near = np.tanh((x[:,41:43].min(1)-.065)/.030)
    drift = np.tanh(x[:,55]/12.)
    return np.column_stack((np.ones(len(x)),left,reach,friction,near,drift,travel,
                            travel**2,travel*friction,travel*near,travel*left,
                            travel*reach,lever**2,lever*side,side**2,
                            side**2*left,lever**2*friction))


def values(net,prior,x):
    """Preserve the original V143 utility as a logged counterfactual at every decision."""
    rows = utility.values(prior,x)
    a = design(x)
    # The branch actor was learned only for the second target stroke. At later
    # steps we use solely the critic's relative advantage over the available set.
    actor = a@net['actor']
    critic = a@net['critic']
    target = np.array([r['target'] for r in rows])
    eligible = np.array([r['fork'] for r in rows])
    delta = np.zeros(len(rows))
    if target.any():
        center = np.median(critic[target])
        delta[target] = 1.5*(critic[target]-center)
    if eligible.any():
        delta[eligible] += actor[eligible]-np.median(actor[eligible])
    for i,r in enumerate(rows):
        old = {k:r[k] for k in ('gain','prob','dual')}
        gain = float(np.clip(old['gain']+LIMIT*np.tanh(delta[i]),-1.,1.))
        r.update(prior=old,gain=gain,credit=dict(residual=float(critic[i]),
                 logit=float(actor[i]) if eligible[i] else 0.,update=gain-old['gain']))
    return rows


def predict(net,prior,*args):
    return values(net,prior,safe.features(*args)) if args[-1] else []


@lru_cache(maxsize=2)
def load(path=MODEL):
    with np.load(path,allow_pickle=False) as src:
        net = {k:src[k] for k in src.files}
    if (set(net)!={'critic','actor'} or
            any(a.shape!=(N,) or not np.isfinite(a).all() for a in net.values())):
        raise ValueError('Invalid V148 policy')
    for a in net.values():
        a.flags.writeable = False
    return net
