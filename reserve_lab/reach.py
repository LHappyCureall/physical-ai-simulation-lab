"""V113/V116 remaining-budget forecasts for Franka pushes three and four."""
from pathlib import Path

import numpy as np


DEST = Path(__file__).resolve().parents[1]/'reference/reserve/learning'
MODEL = DEST/'weights.npz'
OUTPUTS = ('success','shortfall_mm','progress_mm','urgency')
FIELDS = ('remaining','friction','distance','quota','cross','longitudinal','traveled',
          'drift','to_goal_near','route_gap','to_body_near','to_body_far','behind_gap',
          'conditional','predicted_progress','after_distance','after_cross',
          'after_gap','after_drift','neighbor_step','side_step','after_quota')
SCALE = np.array([1.,20.,30.,1.])
CAP = .003
SHAPES = dict(w=(len(FIELDS),24),b=(24,),v=(24,len(OUTPUTS)),c=(len(OUTPUTS),))


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as z:
        if tuple(z['fields'])!=FIELDS or tuple(z['outputs'])!=OUTPUTS:
            raise ValueError('Wrong remaining-budget schema')
        net = {k:z[k] for k in SHAPES}
    if any(net[k].shape!=shape or not np.isfinite(net[k]).all() for k,shape in SHAPES.items()):
        raise ValueError('Invalid remaining-budget weights')
    return net


def _length(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x))


def _gap(poses,goal):
    ray = goal-poses[:,0,:2]
    offsets = poses[:,1:,:2]-poses[:,:1,:2]
    t = np.einsum('ijk,ik->ij',offsets,ray)/np.einsum('ij,ij->i',ray,ray).clip(1.e-12)[:,None]
    return _length(offsets-t.clip(0.,1.)[:,:,None]*ray[:,None]).min(1)


def features(state,origin,goal,remaining,mu,after=None):
    """Observed centers and inferred friction, optionally conditioned on nominal first poses."""
    if remaining not in (3,2):
        raise ValueError('Push three or four required')
    state,origin,goal = np.asarray(state),np.asarray(origin),np.asarray(goal)
    line = goal-origin[0,:2]
    axis = line/max(float(_length(line)),1.e-8)
    cross = np.array([-axis[1],axis[0]])
    target,others = state[0,:2],state[1:,:2]
    delta = goal-target
    d = float(_length(delta))
    gaps = _length(others-target)
    before = target-.060*delta/max(d,1.e-8)
    common = (remaining-2,(mu-.32)/.2,d/.06,max(d-.010,0)/(remaining*.025),
              abs(delta@cross)/.03,(delta@axis)/.06,_length(target-origin[0,:2])/.10,
              _length(others-origin[1:,:2]).max()/.02,(_length(others-goal).min()-.08)/.05,
              (_gap(state[None],goal)[0]-.08)/.05,(gaps.min()-.08)/.05,(gaps.max()-.12)/.08,
              (_length(others-before).min()-.08)/.05)
    n = 1 if after is None else len(after)
    x = np.zeros((n,len(FIELDS)))
    x[:,:len(common)] = common
    if after is not None:
        pos = np.asarray(after)[:,:,:2]
        end = goal-pos[:,0]
        left = _length(end)
        x[:,len(common):] = np.column_stack((
            np.ones(n),(d-left)/.03,left/.06,abs(end@cross)/.03,(_gap(pos,goal)-.08)/.05,
            _length(pos[:,1:]-origin[1:,:2]).max(1)/.02,_length(pos[:,1:]-others).max(1)/.02,
            abs((pos[:,0]-target)@cross)/.03,np.maximum(left-.01,0)/((remaining-1)*.025)))
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite remaining-budget inputs')
    return x.clip(-4.,4.)


def forward(net,x):
    h = np.tanh(x@net['w']+net['b'])
    y = h@net['v']+net['c']
    y[:,::3] = 1./(1.+np.exp(-y[:,::3].clip(-40.,40.)))
    y[:,1] = np.logaddexp(0.,y[:,1])
    return h,y


def predict(net,state,origin,goal,remaining,mu):
    x = features(state,origin,goal,remaining,mu)
    return dict(zip(OUTPUTS,(forward(net,x)[1][0]*SCALE).tolist(),strict=True))


def score(net,state,origin,goal,remaining,mu,after):
    """Smaller fees favor joint success and signed progress at lower shortfall and urgency."""
    if not len(after):
        return np.zeros(0),np.empty((0,len(OUTPUTS)))
    x = features(state,origin,goal,remaining,mu,after)
    y = forward(net,x)[1]
    cost = y@np.array([-.005,.002,-.002,.002])
    return (cost-cost.mean()).clip(-CAP,CAP),y*SCALE
