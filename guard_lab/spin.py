"""V123. Collision-conditioned recurrent forecasts of orientation and tilt."""
from pathlib import Path

import numpy as np

from finale_lab import spin as prior
from finale_lab.spin import (yaw,wrap,observe,pack,history_from,PAST,CLOCK,TAIL,
                             MIN_SPIN,ALPHA,sigmoid)
from object_lab.observations import digest
from pose_lab.geometry import CELL,PADDLE

DIR = Path(__file__).resolve().parents[1]/'reference/guard/world'
PARENT = prior.DIR/'weights.npz'
LEVELS = np.array([5.,15.,45.])
WIDTH = 48


def strike(start,u,tiles,count):
    """Swept rectangle versus oriented target tiles in the plane of the table."""
    a = yaw(start)
    c,t = np.cos(a),np.sin(a)
    axes = np.stack((c,t,-t,c),-1).reshape(*a.shape,2,2)
    normals = np.concatenate((np.broadcast_to(np.eye(2),axes.shape),axes),axis=-2)
    width = (.5*CELL*abs(normals@axes.swapaxes(-2,-1)).sum(-1)
             +abs(normals)@(.5*np.array(PADDLE[:2])))
    centers = tiles[:,None]@axes
    gap = start[...,None,:2]+centers-u[...,None,:2]
    midpoint = gap@normals.swapaxes(-2,-1)
    ray = u[...,2:4]-u[...,:2]
    d = (normals@ray[...,None]).swapaxes(-1,-2)
    moving = abs(d)>1.e-12
    inv = 1./np.where(moving,d,1.)
    arrive = midpoint*inv-width[...,None,:]*abs(inv)
    leave = midpoint*inv+width[...,None,:]*abs(inv)
    outside = abs(midpoint)>width[...,None,:]
    entry = np.where(moving,arrive,np.where(outside,np.inf,-np.inf))
    exit_time = np.where(moving,leave,np.where(outside,-np.inf,np.inf)).min(-1)
    time = np.maximum(entry.max(-1),0.)
    valid = (np.arange(tiles.shape[1])<count[:,None])[:,None]
    tau = np.where(valid&(time<=exit_time)&(time<=1.),time,2.)
    # Average simultaneous strikes instead of choosing an arbitrary tile.
    first = tau.min(-1)
    active = (tau<=1.)&(tau<=first[...,None]+.01)
    normal = np.take_along_axis(normals,entry.argmax(-1)[...,None],axis=-2)
    projection = np.sum(normal*ray[...,None,:],-1)
    normal *= np.sign(projection)[...,None]
    arm = centers-.5*CELL*normal
    lever = (arm[...,0]*normal[...,1]-arm[...,1]*normal[...,0])/CELL
    weights = active/np.maximum(active.sum(-1,keepdims=True),1)
    side = (lever*weights).sum(-1)
    length = np.linalg.norm(ray,axis=-1)
    axial = (abs(projection)*weights).sum(-1)/np.maximum(length,.001)
    return np.stack((np.minimum(first,1.),active.sum(-1),side,axial,side*axial,
                     side*(1.-first)*length*20.,np.cumsum(side*axial,axis=1)),-1)


def signals(parent,obs,u,guide,props,tiles,count):
    s = prior.signals(parent,obs,u,guide,props,tiles,count)
    start = np.concatenate((obs[:,None,0],s['paths'][:,:-1,0]),axis=1)
    s['strike'] = strike(start,u,tiles,count)
    return s


def features(s,p):
    # Reversals in the predicted peak, disagreement of the angular models,
    # torque arm, clearance and relative motion are available before execution.
    curve = p['curve'][...,4]
    last = prior.lag(curve)
    x = np.stack((p['radius']/20.,p['prob']*10.,p['correction']*10.,
                  p['shift']*5.,curve*2.,curve*last*4.,abs(curve-last)*2.,
                  (curve-p['parent']['curve'][...,4])*6.),-1)
    return np.clip(np.concatenate((s['strike'],p['raw'],x,p['risk'][...,-10:]),-1),-5.,5.)


def recurrent(net,x):
    inputs = np.clip((x-net['mean'])/net['scale'],-4.,4.)@net['input']+net['bias']
    state = np.zeros((len(x),WIDTH))
    sequence = []
    for j in range(x.shape[1]):
        state = np.tanh(inputs[:,j]+state@net['memory'])
        sequence.append(state)
    return np.stack(sequence,1)@net['out']+net['offset']


def rotate(q,delta):
    """An increment about the fixed table normal, preserving pitch and roll."""
    x,y,z,w = np.moveaxis(q,-1,0)
    c,t = np.cos(.5*delta),np.sin(.5*delta)
    return np.stack((x*c-y*t,y*c+x*t,z*c+w*t,w*c-z*t),-1)


def predict(net,s,o,parent=None):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    y = recurrent(net,features(s,p))
    j = slice(0,y.shape[1])
    # Cumulative ordinal probabilities of tilt for target, red and green.
    logits = y[...,4:].reshape(*y.shape[:2],3,3)
    tilt_prob = np.minimum.accumulate(sigmoid(logits+net['tilt_bias']),axis=-1)
    masses = -np.diff(np.concatenate((np.ones_like(tilt_prob[...,:1]),tilt_prob,
                                     np.zeros_like(tilt_prob[...,:1])),axis=-1),axis=-1)
    tilt = masses@net['angles']
    gate = sigmoid(y[...,3]+net['gate_bias'])
    terms = np.stack((y[...,0],y[...,1]*gate,np.cumsum(y[...,2],axis=1)),-1)*.15
    correction = np.clip((terms*net['gain'][j]).sum(-1),-.60,.60)
    quat = rotate(p['quaternion'],correction)
    logit = net['temp'][j]*y[...,3]+net['bias_p'][j]
    prob = p['prob']*(1.-net['mix'][j])+net['mix'][j]*sigmoid(logit)
    scale = p['radius']*(1.+.4*gate+.3*tilt_prob[...,0].max(-1))
    radius = np.minimum(scale*net['quantile'][j],180.)
    return dict(parent=p,quaternion=quat,shift=p['shift']+correction,correction=correction,
                terms=terms,radius=radius,prob=prob,tilt_prob=tilt_prob,tilt=tilt,
                gate=gate,scale=scale,raw=y,angular=p['angular'])


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V119 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if (not all(np.isfinite(v).all() for v in net.values())
            or net['gain'].shape!=(4,3) or net['memory'].shape!=(WIDTH,WIDTH)
            or net['out'].shape!=(WIDTH,13) or np.min(net['scale'])<=0.
            or net['input'].shape!=(len(net['scale']),WIDTH)
            or any(net[k].shape!=(4,) for k in ('mix','quantile','temp','bias_p'))
            or np.min(net['quantile'])<=0. or np.min(net['temp'])<=0.
            or not np.all((0.<=net['mix'])&(net['mix']<=1.))):
        raise ValueError('Malformed V123 model')
    net['prior'] = prior.load(PARENT)
    return net


def forecast(net,observed,commands,guides,mu,mass,impulse,layout,history=None):
    """One result per command queue. Feedback contains completed strokes only."""
    if len(commands)!=len(guides) or any(len(c)!=len(g) or not 1<=len(c)<=4
                                        for c,g in zip(commands,guides)):
        raise ValueError('Expected one to four commands per path')
    if not len(commands):
        return []
    n,h = len(commands),max(map(len,commands))
    def pad(rows):
        return np.stack([np.asarray(r)[np.minimum(np.arange(h),len(r)-1)] for r in rows])
    props = np.tile([mu,mass,impulse],(n,1))
    tiles = np.repeat(np.asarray(layout[0])[None],n,0)
    s = signals(net['prior']['prior']['prior']['prior'],np.repeat(observed[None],n,0),pad(commands),pad(guides),props,
                tiles,np.full(n,tiles.shape[1]))
    one = observe(*pack(history,observed),props[:1])
    o = {k:np.broadcast_to(v,(n,*v.shape[1:])) for k,v in one.items()}
    z = predict(net,s,o)
    da = z['shift']
    paths = s['paths']
    paths[:,:,0,3:] = z['quaternion']
    return [(paths[i,:k],s['delta'][i,:k]+da[i,:k],z['radius'][i,:k],z['prob'][i,:k])
            for i,k in enumerate(map(len,commands))]


def batch(net,*args,**kwargs):
    return [(p,d) for p,d,_,_ in forecast(net,*args,**kwargs)]


def apply(net,observed,commands,guide,mu,mass,impulse,layout,history=None):
    return batch(net,observed,[commands],[guide],mu,mass,impulse,layout,history)[0]
