"""V156. Conservative improvement relative to the V148 continuation estimate."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from belief_lab.returns import design,D
from phase_lab import safe
from repeat_lab import credit

ROOT = Path(__file__).resolve().parents[1]/'reference/steady/returns'
WEIGHTS = ROOT/'weights.npz'
MEMBERS = 64


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as f:
        w = f['weights']
    if w.shape!=(2,MEMBERS,D) or not np.isfinite(w).all():
        raise ValueError('Invalid matched ensemble')
    w.flags.writeable = False
    return w


def update(weights,x,rows,liberal=False):
    """Price only relative action values within a body and stroke, without a scene label."""
    if not len(rows):
        return rows
    if len(x)!=len(rows) or not np.isfinite(x).all() or np.any(x[:,0]!=x[0,0]):
        raise ValueError('Mixed decision batch')
    k = 4-int(x[0,0])
    mu = x[0,1]
    mean,sigma = np.zeros(len(x)),np.zeros(len(x))
    support = np.zeros(len(x),dtype=bool)
    target = np.array([r['target'] for r in rows],dtype=bool)
    if k in (0,1) and target.sum()>1:
        samples = design(x[target])@weights[k].T
        samples -= samples.mean(0)
        mean[target],sigma[target] = samples.mean(1),samples.std(1)
        support[target] = True
    if liberal:
        change = .3*np.tanh(mean/.25)
    else:
        # Require a stable sign across bootstrap fits. Outside the estimated
        # high-friction range, smoothly return to the earlier value.
        friction = np.clip((mu-.30)/.10,0.,1.)
        lower = np.sign(mean)*np.maximum(0.,abs(mean)-1.28*sigma-.015)
        change = friction*.12*np.tanh(lower/.18)
    for i,r in enumerate(rows):
        old = {key:r[key] for key in ('gain','dual','prob')}
        gain = float(np.clip(old['gain']+change[i],-1.,1.))
        r.update(prior=old,gain=gain,branch=dict(change=gain-old['gain'],mean=float(mean[i]),
                 sd=float(sigma[i]),support=bool(support[i]),liberal=liberal))
    return rows


def predict(cache,mode,*args):
    if not args[-1]:
        return []
    x = safe.features(*args)
    prior = credit.values(cache['credit148'],cache['utility143'],x)
    return update(cache['stable156'],x,prior,liberal=mode=='unbounded')
