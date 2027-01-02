"""V174. Predict the two components of target motion under a candidate contact."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from reach_lab import contact

ROOT = Path(__file__).resolve().parents[1]/'reference/regain/side'
WEIGHTS = ROOT/'weights.npz'


def axes(u):
    return np.stack((u,u[::-1]*[-1.,1.]))


def features(state,origin,goal,mu,cmd):
    p = state[0,:2]
    ray = cmd[:,2:4]-cmd[:,:2]
    length = np.linalg.norm(ray,axis=1)
    ref = goal-origin[0,:2]
    if (length<.001).any() or np.linalg.norm(ref)<.001 or not np.isfinite(cmd).all():
        raise ValueError('Degenerate ray or task')
    u = ray/length[:,None]
    left = u[:,::-1]*[-1.,1.]
    frame = axes(ref/np.linalg.norm(ref))
    along,side = (u@frame.T).T
    lever = ((cmd[:,:2]-p)*left).sum(1)/.018
    end = ((cmd[:,2:4]-p)*u).sum(1)/.04
    x,y,z,w = state[0,3:7]
    yaw = np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z))
    a = yaw-np.arctan2(u[:,1],u[:,0])
    offset = state[1:,:2]-p
    front,lat = u@offset.T,left@offset.T
    close = np.exp(-np.square(lat/.052)-np.square((front-.051)/.062))
    clutter = close.sum(1)
    bias = (close*lat).sum(1)/.030
    t = (length-.060)/.045
    friction = (mu-.35)/.12
    one = np.ones(len(t))
    base = np.column_stack((one,lever,abs(lever),lever**2,along,side,end,t,
                            np.sin(2*a),np.cos(2*a),np.sin(4*a),np.cos(4*a),
                            clutter,bias,one*friction,t*t,lever*abs(lever),
                            left@(goal-p)/.050,u@(goal-p)/.080))
    X = np.column_stack((base,t[:,None]*base[:,[1,2,3,4,5,8,9,10,11,12,13,14]],
                         lever[:,None]*base[:,[4,5,8,9,10,11,12,13,14]],t*lever**2,
                         end*clutter,end*bias,side*friction))
    return np.clip(X,-4.,4.),u,left,frame


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as z:
        m = dict(z)
    if (m['beta'].shape!=(44,2) or m['inverse'].shape!=(44,44)
            or m['limit'].shape!=() or not m['limit']>0.
            or any(not np.isfinite(w).all() for w in m.values())):
        raise ValueError('Malformed response fit')
    return m


def forecast(model,state,origin,goal,mu,cmd):
    X,u,left,frame = features(state,origin,goal,mu,cmd)
    forward,lateral = (X@model['beta']).T
    displacement = forward[:,None]*u+lateral[:,None]*left
    delta = 1000.*frame@(goal-state[0,:2])
    gap = delta-displacement@frame.T
    leverage = np.sum((X@model['inverse'])*X,axis=1)
    return gap,delta,leverage/model['limit']


def active(state,origin,goal,remaining):
    ref = goal-origin[0,:2]
    if remaining>3 or np.linalg.norm(ref)<.001:
        return False
    error = axes(ref/np.linalg.norm(ref))@(goal-state[0,:2])
    return bool(abs(error[1])>.006 and .010<np.linalg.norm(error)<.090
                and np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()<.019
                and abs(state[0,2]-origin[0,2])<.004)


def propose(net,state,origin,goal,mu,geometry):
    p = state[0,:2]
    d = goal-p
    turn = np.repeat([-65.,-39.,-21.,-8.,8.,21.,39.,65.],3)
    offset = np.tile([0.,-.008,.008],8)
    angles = np.arctan2(d[1],d[0])+np.deg2rad(turn)
    travel = np.linalg.norm(d)*np.cos(np.deg2rad(turn))*np.clip(.93+mu*.2,.95,1.04)
    moves,ok = contact.rays(geometry,p,angles,offset,travel)
    if not ok.any():
        return []
    gap,initial,risk = forecast(net,state,origin,goal,mu,moves)
    score = np.linalg.norm(gap,axis=1)+.35*abs(gap[:,1])+2.*risk
    ok &= (risk<=1.) & (abs(gap[:,1])<abs(initial[1])-2.) & (score<np.linalg.norm(initial))
    # Diversity among the best supported rays. Never remove inherited proposals.
    picks = []
    for j in np.argsort(score,kind='stable'):
        if ok[j] and all(abs(turn[j]-turn[i])>=15. for i in picks):
            picks.append(j)
            if len(picks)==2:
                break
    return moves[picks].tolist()


def assess(net,state,origin,goal,mu,candidates):
    """Bounded surcharge in metres. It never relaxes a verifier or rewards novelty."""
    result = [{} for _ in candidates]
    ids = [i for i,c in enumerate(candidates) if c['body']==0]
    if ids:
        commands = np.array([candidates[i]['commands'][0] for i in ids])
        errors,_,risk = forecast(net,state,origin,goal,mu,commands)
        for i,gap,r in zip(ids,errors,risk,strict=True):
            miss = min(2.,.09*abs(gap[1])+.025*abs(gap[0]))
            fee = miss+(2.-miss)*min(1.,max(0.,float(r)))
            result[i] = dict(error_mm=gap.tolist(),leverage=float(r),fee_m=.001*float(fee))
    return result
