"""V115. Conditional negative, unresolved and positive target-spin trajectories."""
from pathlib import Path

import numpy as np

from anchor_lab.spin import lag
from object_lab.observations import digest
from rescue_lab import spin as prior
from rescue_lab.spin import (yaw,wrap,sigmoid,history_from,observe,pack,PAST,TAIL,
                             ALPHA,CLOCK,signals)
from vector_lab.spin import MIN_SPIN


DIR = Path(__file__).resolve().parents[1]/'reference/reserve/world'
PARENT = prior.DIR/'weights.npz'
SIGNS = np.array([-1.,0.,1.])


def features(s,z):
    """Use shared V111 features from the measured prefix and the simulated sweep."""
    curve = z['curve']
    angle = s['turn']+z['shift']-lag(z['shift'])
    event = np.stack((s['hit'],s['early'],z['prob']*6.,z['radius']/30.,
                      abs(angle)*3.,s['onset']),-1)
    trace = np.concatenate((curve[...,2:8],angle[...,None]*4.,z['terms']*4.,
                            s['odd'][...,:3],s['bins']*5.),-1)
    crossed = (trace[...,[2,6,11],None]*event[...,None,:]).reshape(*angle.shape,-1)
    odd = np.concatenate((z['reg'][...,:45],trace,crossed,lag(trace),np.cumsum(trace,axis=1)),-1)
    even = np.concatenate((z['risk'][...,:30],event,abs(trace),np.maximum.accumulate(event,axis=1),
                           abs(z['reg'][...,:16])),axis=-1)
    return dict(odd=np.clip(odd,-4.,4.),even=np.clip(even,-4.,4.),angle=angle)


def profiles(net,x):
    """The two active modes share weights under a change of sign."""
    e,d = x['even'],x['odd']
    h = slice(0,d.shape[1])
    active = sigmoid((e@net['active'])*net['active_temp'][h]+net['active_bias'][h])
    positive = sigmoid((d@net['sign'])*net['sign_temp'][h])
    weights = np.stack((active*(1.-positive),1.-active,active*positive),-1)
    mean = d@net['orientation']
    departure = e@net['strength']
    raw = np.stack((mean-departure,d@net['still'],mean+departure),axis=-2)
    curve = np.clip(raw[...,:9],-4.,4.)
    curve[...,0,4] = np.minimum(curve[...,0,4],-MIN_SPIN)
    curve[...,1,4] = np.clip(curve[...,1,4],-MIN_SPIN,MIN_SPIN)
    curve[...,2,4] = np.maximum(curve[...,2,4],MIN_SPIN)
    return dict(branch=curve,weights=weights,positive=positive,active=active,
                offsets=np.clip(raw[...,9:],-.85,.85))


def candidates(s,x,b,weights=None):
    """Causal mixture over endpoint, incremental and integrated angle residuals."""
    w = b['weights'] if weights is None else weights
    raw = b['offsets']
    direct,increment = np.moveaxis((raw*w[...,None]).sum(-2),-1,0)
    curve = (b['branch']*w[...,None]).sum(-2)
    physical = prior.integral(curve)/s['inertia']-x['angle']
    terms = np.stack((direct,np.cumsum(increment,axis=1),
                      np.cumsum(np.clip(physical,-1.,1.),axis=1)),-1)
    return curve,terms


def predict(net,s,o,training=False,parent=None):
    z = prior.predict(net['prior'],s,o) if parent is None else parent
    x = features(s,z)
    b = profiles(net,x)
    curve,terms = candidates(s,x,b)
    h = slice(0,terms.shape[1])
    shift = np.clip((terms*net['gain'][h]).sum(-1),-.75,.75)
    target = np.diff(curve[...,[4,5,6,8]],axis=-1)*.001
    external = z['inc'][...,2]
    inc = np.stack((target,external-target,external),-1)
    w = b['weights']
    spread = np.sqrt((w*(b['offsets'][...,0]-terms[...,:1])**2).sum(-1))
    width = np.sqrt((w*(b['branch'][...,4]-curve[...,4,None])**2).sum(-1))
    danger = np.stack((spread*5.,width,1.-(w*w).sum(-1),abs(curve[...,4]),
                       abs(curve[...,4]-z['curve'][...,4]),abs(shift)*4.,
                       abs(x['angle'])*3.,z['prob']*10.,z['radius']/25.),-1)
    risk = np.concatenate((x['even'],danger,np.maximum.accumulate(danger,axis=1),
                           np.cumsum(danger,axis=1)*.5),-1)
    out = dict(**b,curve=curve,terms=terms,inc=inc,risk=np.clip(risk,-5.,5.),parent=z,
               observed=z['observed'],shift=shift+z['shift'],correction=shift)
    if training:
        return out
    scale = np.exp(np.clip(out['risk']@net['scale'],0.,4.))
    radius = np.minimum(180.,net['quantile'][h]*scale)
    score = out['risk']@net['classify']
    return dict(**out,radius=radius,prob=sigmoid(net['temperature'][h]*score+net['offset'][h]))


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V111 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if (not all(np.isfinite(v).all() for v in net.values()) or net['gain'].shape!=(4,3)
            or any(net[k].shape!=(4,) for k in ('quantile','offset','temperature','active_temp',
                                               'active_bias','sign_temp'))
            or any(np.min(net[k])<=0. for k in ('quantile','sign_temp','temperature','active_temp'))):
        raise ValueError('Malformed V115 weights')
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
    s = signals(net['prior']['prior'],np.repeat(observed[None],n,0),pad(commands),pad(guides),props,
                tiles,np.full(n,tiles.shape[1]))
    one = observe(*pack(history,observed),props[:1])
    o = {k:np.broadcast_to(v,(n,*v.shape[1:])) for k,v in one.items()}
    z = predict(net,s,o)
    da = z['shift']
    half = .5*(s['nominal']+da)
    paths = s['paths']
    paths[:,:,0,5],paths[:,:,0,6] = np.sin(half),np.cos(half)
    return [(paths[i,:k],s['delta'][i,:k]+da[i,:k],z['radius'][i,:k],z['prob'][i,:k])
            for i,k in enumerate(map(len,commands))]


def batch(net,*args,**kwargs):
    return [(p,d) for p,d,_,_ in forecast(net,*args,**kwargs)]


def apply(net,observed,commands,guide,mu,mass,impulse,layout,history=None):
    return batch(net,observed,[commands],[guide],mu,mass,impulse,layout,history)[0]
