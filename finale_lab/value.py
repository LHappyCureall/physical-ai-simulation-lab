"""V117–118. Terminal joint probability, discounted return and excess target error."""
from functools import lru_cache
from pathlib import Path

import numpy as np


DEST = Path(__file__).resolve().parents[1]/'reference/finale/learning'
MODEL = DEST/'weights.npz'
OUTPUTS = ('success','return','miss_mm')
SCALE = np.array([1.,1.,15.])
UTILITY = np.array([.90,.55,-.08])
TEMPERATURE = .35
FIELDS = ('last','friction','start_distance','start_gap','start_drift','goal_clearance',
          'after_distance','miss','inside','residual_cross','residual_forward','progress',
          'step','side_step','after_gap','after_drift','drift_margin','neighbor_motion',
          'route_clearance','follow_approach','stroke','speed','aim','offset','backoff',
          'paddle_gap','tip_gap','last_miss','last_margin')
SHAPES = dict(w=(len(FIELDS),28),b=(28,),v=(28,len(OUTPUTS)),c=(len(OUTPUTS),))


@lru_cache(maxsize=4)
def load(path=MODEL):
    with np.load(path,allow_pickle=False) as z:
        if tuple(z['fields'])!=FIELDS or tuple(z['outputs'])!=OUTPUTS:
            raise ValueError('Invalid terminal value schema')
        weights = {k:z[k] for k in SHAPES}
    for k,a in weights.items():
        if a.shape!=SHAPES[k] or not np.isfinite(a).all():
            raise ValueError('Invalid terminal weights')
        a.flags.writeable = False
    return weights


def _norm(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x))


def features(state,origin,goal,remaining,mu,cmd,after):
    """Only the first command and nominal endpoint are needed, even on push four."""
    cmd,after = np.asarray(cmd),np.asarray(after)
    if (remaining not in (1,2) or cmd.shape!=(len(cmd),5) or after.ndim!=3 or
            after.shape[:2]!=(len(cmd),3) or after.shape[-1]<2 or np.any(cmd[:,4]<=0)):
        raise ValueError('Require fourth or fifth push and aligned nominal poses')
    state,origin,goal = np.asarray(state),np.asarray(origin),np.asarray(goal)
    target,others = state[0,:2],state[1:,:2]
    ray = goal-target
    distance = float(_norm(ray))
    axis = ray/max(distance,1.e-8)
    cross = np.array([-axis[1],axis[0]])
    last = float(remaining==1)
    x = np.empty((len(cmd),len(FIELDS)))
    x[:,:6] = last,(float(mu)-.32)/.2,distance/.04,(_norm(others-target).min()-.08)/.04,(
        _norm(others-origin[1:,:2]).max()/.020),(_norm(others-goal).min()-.08)/.04
    pos,peers = after[:,0,:2],after[:,1:,:2]
    delta = goal-pos
    left = _norm(delta)
    miss = np.maximum(0.,left-.010)
    move = pos-target
    gap = _norm(peers-pos[:,None]).min(1)
    drift = _norm(peers-origin[1:,:2]).max(1)
    shake = _norm(peers-others).max(1)
    heading = delta/left.clip(1.e-8)[:,None]
    relative = peers-pos[:,None]
    length = np.einsum('ijk,ik->ij',relative,heading).clip(0.,left[:,None])
    clear = _norm(relative-length[:,:,None]*heading[:,None]).min(1)
    follow = _norm(relative+.060*heading[:,None]).min(1)
    stroke = cmd[:,2:4]-cmd[:,:2]
    travel = _norm(stroke)
    unit = stroke/travel.clip(1.e-8)[:,None]
    arm = target-cmd[:,:2]
    offset = abs(arm[:,0]*unit[:,1]-arm[:,1]*unit[:,0])
    x[:,6:] = np.column_stack((
        left/.025,miss/.015,((.010-left)/.005).clip(-1.,1.),abs(delta@cross)/.02,
        (delta@axis)/.03,(distance-left)/.025,_norm(move)/.03,abs(move@cross)/.02,
        (gap-.08)/.04,drift/.020,((.020-drift)/.008).clip(-1.,1.),shake/.02,
        (clear-.08)/.04,(follow-.08)/.05,travel/.04,travel/cmd[:,4]/.10,
        unit@axis,offset/.03,(_norm(arm)-.06)/.04,
        (_norm(others-cmd[:,None,:2]).min(1)-.07)/.05,
        (_norm(others-cmd[:,None,2:4]).min(1)-.07)/.05,last*miss/.015,
        last*((.010-left)/.005).clip(-1.,1.)))
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite terminal value inputs')
    return x.clip(-4.,4.)


def forward(net,x):
    h = np.tanh(x@net['w']+net['b'])
    y = h@net['v']+net['c']
    y[:,0] = 1./(1.+np.exp(-y[:,0].clip(-40.,40.)))
    y[:,2] = np.logaddexp(0.,y[:,2])
    return h,y


def predict(net,state,origin,goal,remaining,mu,cmd,after):
    """Expected terminal miss in mm is the excess outside the 10 mm goal disk."""
    if not len(cmd) and not len(after):
        return {k:np.empty(0) for k in OUTPUTS}
    x = features(state,origin,goal,remaining,mu,cmd,after)
    y = forward(net,x)[1]*SCALE
    return {k:y[:,i] for i,k in enumerate(OUTPUTS)}


def utility(pred):
    """Policy score shared with the offline two-arm policy gradient, higher is better."""
    return (UTILITY[0]*(pred['success']-.5)+UTILITY[1]*pred['return']+
            UTILITY[2]*pred['miss_mm']/SCALE[2])
