"""V138. Constrained improvement over physically verified Franka contacts."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .contact_model import features as geometry

ROOT = Path(__file__).resolve().parents[1]/'reference/phase/safe'
MODEL = ROOT/'weights.npz'
TEMPERATURE = .35
LIMIT = .06
MAX_DUAL = 2.5


def features(observed,initial,goal,remaining,mu,mass,history,candidates):
    x,_ = geometry(observed,initial,goal,remaining,mu,mass,history,candidates)
    g = np.asarray(goal)-initial[0,:2]
    u = g/max(np.linalg.norm(g),1.e-6)
    axes = np.stack((u,[-u[1],u[0]]),axis=1)
    future = np.array([f['path'][0][0][:2] for f in candidates])
    miss = (future-goal)@axes
    error = (observed[0,:2]-goal)@axes
    gain = np.linalg.norm(error)-np.linalg.norm(miss,axis=1)
    return np.column_stack((x,miss,np.abs(miss),gain,np.broadcast_to(error,miss.shape)))


def values(net,x):
    a = np.clip((x-net['mean'])/net['scale'],-4.,4.)
    a = np.tanh(a@net['W1']+net['b1'])
    y = a@net['W2']+net['b2']
    logit = net['offset']+net['slope']*y[:,1]
    return np.clip(y[:,0],-1.,1.),1./(1.+np.exp(-np.clip(logit,-40.,40.)))


def improve(return_q,cost_q,dual,valid):
    """KL-regularized policy relative to uniform mass on feasible commands."""
    if (not np.all(np.any(valid,axis=1)) or return_q.shape!=cost_q.shape
            or return_q.shape!=valid.shape or not 0.<=dual<=MAX_DUAL):
        raise ValueError('Invalid policy support')
    z = np.where(valid,(return_q-dual*cost_q)/TEMPERATURE,-np.inf)
    p = np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def charge(rl,disabled=False):
    if not np.isfinite([rl['gain'],rl['dual'],rl['prob']]).all() or not (
            -1.<=rl['gain']<=1. and 0.<=rl['dual']<=MAX_DUAL and 0.<=rl['prob']<=1.):
        raise ValueError('Invalid continuation forecast')
    # The unconstrained MPC remains the reference. This change can favor a queue
    # by at most 6 mm and disfavor it by at most 10 mm.
    return 0. if disabled else max(-.006,min(.010,-.010*(rl['gain']-rl['dual']*rl['prob'])))


@lru_cache(maxsize=2)
def load(path=MODEL):
    with np.load(path,allow_pickle=False) as f:
        net = {k:f[k] for k in ('W1','b1','W2','b2','mean','scale','dual','offset','slope')}
    n,h = net['W1'].shape
    if (net['W2'].shape!=(h,2) or net['b2'].shape!=(2,) or net['b1'].shape!=(h,)
            or net['mean'].shape!=(n,) or net['scale'].shape!=(n,) or np.any(net['scale']<=0)
            or not 0.<=float(net['slope'])<=1. or not 0.<=float(net['dual'])<=MAX_DUAL
            or any(not np.isfinite(v).all() for v in net.values())):
        raise ValueError('Invalid constrained policy')
    return net


def predict(net,*args):
    g,c = values(net,features(*args))
    return [dict(gain=float(a),prob=float(b),dual=float(net['dual'])) for a,b in zip(g,c,strict=True)]
