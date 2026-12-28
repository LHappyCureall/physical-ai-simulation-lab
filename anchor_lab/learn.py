"""Pre-search proposal support, conservative action values and a distilled V103 sampler."""
from pathlib import Path

import numpy as np

from vector_lab.learn import (FIELDS,SD,SHAPES,context,density,encode,forward,logp,propose)

DEST = Path(__file__).resolve().parents[1]/'reference/anchor/learning'
MODEL = DEST/'weights.npz'
SUPPORT = ('remaining','friction','turn','angle','across','max_drift','width','near_span',
           'clearance','end_gap','target_gap','route_gap','workspace','rear')
INTERACT = (0,1,3,5,10,11,12,16,17,18)
QDIM = 1+len(FIELDS)+4+3+3+4*len(INTERACT)
EXTRA = dict(support_w=(len(SUPPORT)+1,),calibration=(2,),cutoff=(1,),
             critic=(QDIM,),covariance=(QDIM,QDIM))


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as data:
        if (tuple(data['fields'])!=FIELDS or not np.array_equal(data['sd'],SD)
                or tuple(data['support'])!=SUPPORT):
            raise ValueError('Wrong policy schema')
        net = {k:data[k] for k in {**SHAPES,**EXTRA}}
    if (any(not np.isfinite(net[k]).all() or net[k].shape!=s for k,s in {**SHAPES,**EXTRA}.items())
            or net['calibration'][0]<=0. or not 0.<net['cutoff'][0]<1.):
        raise ValueError('Invalid anchor checkpoint')
    return net


def threshold(net):
    return float(net['cutoff'][0])


def features(state,origin,goal,geometry,mu):
    """Geometry of a direct sweep in the goal frame, before generating or auditing actions."""
    x,j,*_ = context(state,origin,goal,geometry,mu)
    tiles = geometry[0]
    delta = goal-state[0,:2]
    distance = np.linalg.norm(delta)
    along = delta/distance
    side = np.array([-along[1],along[0]])
    near = tiles[1:].reshape(-1,2)
    offset = near-state[0,:2]
    residual = offset-(offset@along).clip(0.,distance)[:,None]*along
    route = np.linalg.norm(residual,axis=1).min()
    goal_gap = np.linalg.norm(near-goal,axis=1).min()
    tile_gap = np.linalg.norm(near[:,None]-tiles[0],axis=2).min()
    back = (tiles[0]-state[0,:2])@along
    f = np.array([x[1],x[0],x[19],abs(x[3]),abs(x[5]),max(x[12],x[15]),
                  x[8]+x[9]-1.,np.ptp(tiles[j]@side)/.04-1.,x[16],
                  (goal_gap-.06)/.025,(tile_gap-.06)/.035,(route-.06)/.025,
                  abs(state[0,1])/.04,-back.min()/.025-1.])
    if not np.isfinite(f).all():
        raise ValueError('Invalid support features')
    return f.clip(-3.,3.)


def logit(net,x):
    w = net['support_w']
    return x@w[:-1]+w[-1]


def probability(net,x):
    slope,offset = net['calibration']
    return np.exp(-np.logaddexp(0.,-slope*logit(net,x)-offset))


def support(net,state,origin,goal,geometry,mu):
    return float(probability(net,features(state,origin,goal,geometry,mu)))


def basis(x,action):
    """The same standardized command coordinates as the generator."""
    a = np.asarray(action,dtype=float).clip(-3.,3.)
    interactions = (x[:,INTERACT,None]*a[:,None]).reshape(len(x),-1)
    r = a[:,1:]
    return np.column_stack((np.ones(len(x)),x,a,r*r,r*np.roll(r,-1,axis=1),interactions))


def value(net,x,action):
    """Offline conservative estimate, with a separate leverage penalty."""
    z = basis(x,action)
    mean = z@net['critic']
    leverage = np.sqrt(np.maximum(((z@net['covariance'])*z).sum(1),0.))
    return mean-.60*leverage,mean,leverage
