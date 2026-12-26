"""Bounded lateral correction and execution-return terms after the second push."""
from pathlib import Path

import numpy as np

from relay_lab import learn as relay


DEST = Path(__file__).resolve().parents[1]/'reference/lateral/learning'
MODEL = DEST/'weights.npz'
FIELDS = relay.FIELDS+('last','offset','lateral_gain','approach','remaining_gap',
                       'signed_landing','lateral_drive','first_abs')
HIDDEN = 32
SHAPES = dict(w=(len(FIELDS),HIDDEN),b=(HIDDEN,),v=(HIDDEN,2),c=(2,))
LATERAL = .003
RETURN = .002
SCALE_MM = 20.


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as data:
        if tuple(data['fields'])!=FIELDS:
            raise ValueError('Wrong lateral inputs')
        net = {k:data[k] for k in SHAPES}
    if any(net[k].shape!=shape or not np.isfinite(net[k]).all() for k,shape in SHAPES.items()):
        raise ValueError('Invalid lateral weights')
    return net


def frame(origin,goal):
    axis = goal-origin[0,:2]
    along = axis/max(np.linalg.norm(axis),1.e-8)
    return along,np.array([-along[1],along[0]])


def features(pool,observed,origin,goal,remaining,mu,mass):
    """Use the measured initial line, independent of the latest goal bearing."""
    basic = relay.features(pool,observed,origin,goal,remaining,mu,mass)
    along,across = frame(origin,goal)
    start = observed[0,:2]-goal
    offset = start@across
    sign = np.sign(offset)
    signed = np.array([p['path'][0][0][:2] for p in pool])-goal
    commands = np.array([p['commands'][0] for p in pool])
    drive = commands[:,2:4]-commands[:,:2]
    end = signed@across
    first = abs(end)*1000./SCALE_MM
    one = np.ones(len(pool))
    x = np.column_stack((basic,one*(remaining==1),one*abs(offset)/.025,
                         (abs(offset)-abs(end))/.020,one*(start@along)/.05,
                         (signed@along)/.04,end*sign/.025,(drive@across)*sign/.05,first))
    if not np.isfinite(x).all():
        raise ValueError('Invalid lateral features')
    # Preserve the full solver estimate for the residual connection.
    x[:,:-1] = x[:,:-1].clip(-3.,3.)
    return x


def forward(net,x):
    h = np.tanh(x@net['w']+net['b'])
    y = h@net['v']+net['c']
    y[:,0] += x[:,-1]
    return h,y


def costs(scores,feasible):
    """Center over the feasible subset, then apply the separate amplitude limits."""
    out = np.zeros_like(scores,dtype=float)
    ids = np.flatnonzero(feasible)
    if len(ids)>1:
        p = scores[ids].copy()
        p[:,0] = np.maximum(p[:,0],0.)
        out[ids] = (p-p.mean(axis=0)).clip(-1.,1.)*np.array([LATERAL,-RETURN])
    return out


def predict(net,pool,observed,origin,goal,remaining,mu,mass,*,diagnostics=False):
    """Columns are lateral and return costs in meters. Optional forecasts cover all plans."""
    if remaining not in (1,2,3) or not pool:
        zero = np.zeros((len(pool),2))
        return (zero,None,None) if diagnostics else zero
    x = features(pool,observed,origin,goal,remaining,mu,mass)
    _,scores = forward(net,x)
    fees = costs(scores,[f['feasible'] for f in pool])
    if diagnostics:
        return fees,SCALE_MM*np.maximum(scores[:,0],0.),scores[:,1]
    return fees
