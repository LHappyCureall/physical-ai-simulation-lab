"""V119. Joint angular momentum transport and causal SO(3) residuals."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from reserve_lab import spin as prior
from reserve_lab.spin import (lag,yaw,wrap,sigmoid,history_from,observe,pack,PAST,TAIL,
                              ALPHA,CLOCK,MIN_SPIN)


DIR = Path(__file__).resolve().parents[1]/'reference/finale/world'
PARENT = prior.DIR/'weights.npz'
# mN m s. Compress rare overturns on the two transverse axes before fitting.
UNITS = np.asarray([[.003,.003,.4],[.001,.001,.15],[.001,.001,.1],[.04,.04,.4]])


def signals(parent,obs,u,guide,props,tiles,count):
    s = prior.signals(parent,obs,u,guide,props,tiles,count)
    start = np.concatenate((obs[:,None],s['paths'][:,:-1]),axis=1)
    v = s['paths'][...,:2]-start[...,:2]
    arm = u[...,2:4]-u[...,:2]
    axis = arm/np.maximum(np.linalg.norm(arm,axis=-1,keepdims=True),.001)
    start_to_body = start[...,:2]-u[:,:,None,:2]
    to_target = start[...,:2]-start[:,:,:1,:2]
    def project(x):
        along = (x*axis[:,:,None,:]).sum(-1)
        across = x[...,1]*axis[:,:,None,0]-x[...,0]*axis[:,:,None,1]
        return np.stack((along,across),-1)
    turn = wrap(yaw(s['paths'])-yaw(start))
    bodies = np.concatenate((project(start_to_body)*14.,project(to_target)*12.,
                             project(v)*40.,turn[...,None]*7.,start[...,3:5]*300.,
                             s['paths'][...,3:5]*300.),axis=-1)
    s['sweep'] = np.concatenate((axis,bodies.reshape(*u.shape[:2],-1)),axis=-1)
    return s


def compose(heading,rot):
    """Left-multiply an xyzw heading by Exp(world-frame rotation vector)."""
    half = .5*np.linalg.norm(rot,axis=-1)
    x,y,z = np.moveaxis(rot*(.5*np.sinc(half/np.pi))[...,None],-1,0)
    w = np.cos(half)
    c,t = np.cos(.5*heading),np.sin(.5*heading)
    return np.stack((x*c+y*t,y*c-x*t,z*c+w*t,w*c-z*t),axis=-1)


def features(s,parent):
    a = parent
    turn = s['turn']+a['shift']-lag(a['shift'])
    local = np.stack((s['hit'],s['early'],s['onset'],a['prob']*12.,a['radius']/20.,
                      a['shift']*5.,turn*3.,np.broadcast_to(s['inertia']*2000.,turn.shape)),-1)
    x = np.concatenate((s['sweep'],s['even'][...,:18],s['odd'][...,:9],
                        a['weights'],a['curve'],a['terms']*5.,local,lag(local)),axis=-1)
    return np.clip(x,-4.,4.)


def dynamics(net,s,parent):
    x = features(s,parent)
    norm = np.clip((x-net['center'])/net['scale_x'],-4.,4.)
    h = np.tanh(norm@net['hidden']+net['bias'])
    y = h@net['projection']+net['intercept']
    response = y[...,:108].reshape(*x.shape[:2],9,4,3)
    angular = np.sinh(np.clip(response,-5.,5.))*UNITS
    angular[...,0,2] += parent['curve']
    angle = np.expm1(np.clip(y[...,108:],0.,8.))*.01
    # Separate intrinsic spin of each body and total orbital component.
    # A fixed spatial origin makes net change the external contribution.
    delta = np.diff(angular[...,[4,5,6,8],:,:],axis=2)*.001
    target = delta[...,0,:]
    rest = delta[...,1:,:].sum(-2)
    exchange = np.stack((target,rest,target+rest),axis=-2)
    return dict(angular=angular,tilt=angle,exchange=exchange,curve=angular[...,0,2],
                inc=exchange[...,2],response=response,raw=x)


def design(net,s,parent,d):
    """Use only predicted profiles, including earlier predicted strokes."""
    response = d['response']
    early = response[...,:4,:,:].mean(-3)
    tail = response[...,5:,:,:].mean(-3)
    transport = np.stack((early,response[...,4,:,:],tail,tail-early),axis=-3)
    transport = transport.reshape(*early.shape[:2],-1)
    local = np.concatenate((transport,np.log1p(d['tilt']*100.)),axis=-1)
    mixed = np.concatenate((local,lag(local),np.cumsum(local,axis=1)*.5),axis=-1)
    turn = s['turn']+parent['shift']-lag(parent['shift'])
    physical = prior.prior.integral(d['curve'])/s['inertia']-turn
    x = np.concatenate((d['raw'],mixed*net['transport']),axis=-1)
    return np.clip(x,-4.,4.),np.cumsum(np.clip(physical,-.8,.8),axis=1)*net['transport']


def terms(net,s,parent,d):
    x,physical = design(net,s,parent,d)
    r = x@net['correction']
    return np.stack((r[...,2],np.cumsum(r[...,3],axis=1),physical),-1),r[...,:2]


def apply_terms(heading,terms,tilt,gain):
    correction = np.clip((terms*gain).sum(-1),-.75,.75)
    # Endpoint tilt is small on the tabletop. Limit the roll/pitch residual
    # to one degree per axis, while predicting transient tilt independently.
    rotation = np.concatenate((np.clip(tilt,-.01745,.01745),correction[...,None]),axis=-1)
    q = compose(heading,rotation)
    return q,wrap(yaw(q)-heading)


def predict(net,s,o,training=False,parent=None):
    a = prior.predict(net['prior'],s,o) if parent is None else parent
    d = dynamics(net,s,a)
    corrections,tilt = terms(net,s,a,d)
    h = slice(0,tilt.shape[1])
    q,change = apply_terms(s['nominal']+a['shift'],corrections,tilt,net['gain'][h])
    impulse = np.linalg.norm(d['exchange'],axis=-1).sum(-2)*1000.
    extra = np.concatenate((abs(corrections)*3.,np.log1p(d['tilt']*100.),impulse,
                            abs(change[...,None])*5.),axis=-1)
    risk = np.concatenate((a['risk'][...,:72],a['prob'][...,None]*12.,a['radius'][...,None]/25.,
                           extra,np.maximum.accumulate(extra,axis=1)),axis=-1)
    result = dict(**d,parent=a,observed=a['observed'],terms=corrections,rotation_xy=tilt,quaternion=q,
                  correction=change,shift=a['shift']+change,risk=np.clip(risk,-5.,5.))
    if training:
        return result
    scale = np.exp(np.clip(result['risk']@net['scale'],0.,4.))
    radius = np.minimum(180.,net['quantile'][h]*scale)
    logit = net['temperature'][h]*(result['risk']@net['classify'])+net['offset'][h]
    return dict(**result,radius=radius,prob=sigmoid(logit))


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V115 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if (not all(np.isfinite(v).all() for v in net.values()) or net['gain'].shape!=(4,3)
            or net['projection'].shape!=(72,111) or np.min(net['scale_x'])<=0.
            or any(net[k].shape!=(4,) for k in ('quantile','offset','temperature'))
            or np.min(net['quantile'])<=0. or np.min(net['temperature'])<=0.):
        raise ValueError('Malformed V119 weights')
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
    s = signals(net['prior']['prior']['prior'],np.repeat(observed[None],n,0),pad(commands),pad(guides),props,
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
