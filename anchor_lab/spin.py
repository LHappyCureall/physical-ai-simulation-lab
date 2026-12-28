"""V106. Contact timing, phase-wise angular momentum and confidence-weighted yaw."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from vector_lab import spin as prior
from vector_lab.spin import yaw,wrap,TAIL,ALPHA,sigmoid


DIR = Path(__file__).resolve().parents[1]/'reference/anchor/world'
PARENT = prior.DIR/'weights.npz'


def lag(x):
    return np.concatenate((np.zeros_like(x[:,:1]),x[:,:-1]),axis=1)


def signals(parent,obs,u,guide,props,tiles,count):
    """Only pre-command features. Track the minimum separation along the predicted sweep."""
    s = prior.signals(parent['prior'],obs,u,guide,props,tiles,count)
    z = prior.predict(parent,s)
    radius,prob = prior.intervals(parent,z)
    nominal = s['nominal']+z['shift']
    turn = wrap(np.diff(nominal,axis=1,prepend=yaw(obs[:,0,None])))
    paths = s['paths']
    start = np.concatenate((obs[:,None],paths[:,:-1]),1)
    v = paths[...,:2]-start[...,:2]
    relative = v[:,:,1:]-v[:,:,:1]
    gap = start[:,:,1:,:2]-start[:,:,:1,:2]
    dot = lambda a,b:(a*b).sum(-1)
    speed = np.maximum(.002,np.linalg.norm(relative,axis=-1))
    near = np.clip(-dot(gap,relative)/speed**2,0.,1.)
    dist = np.linalg.norm(gap+near[...,None]*relative,axis=-1)
    weight = sigmoid(105.*(.067-dist))
    w = weight/(weight.sum(-1,keepdims=True)+.05)
    time = (near*w).sum(-1)
    orbit = ((gap[...,0]*relative[...,1]-gap[...,1]*relative[...,0])/speed*w).sum(-1)
    length = np.maximum(.001,np.linalg.norm(u[...,2:4]-u[...,:2],axis=-1))
    axis = (u[...,2:4]-u[...,:2])/length[...,None]
    lever = u[...,:2]-start[:,:,0,:2]
    approach = -dot(lever,axis)
    side = lever[...,0]*axis[...,1]-lever[...,1]*axis[...,0]
    predicted = np.clip((approach-.032)/length,0.,1.)
    # A near-stationary target can be a consequence of moving a neighbor.
    move = np.linalg.norm(v[:,:,0],axis=-1)
    d0 = np.linalg.norm(gap,axis=-1).min(-1)
    off = np.sqrt(np.maximum(0.,((axis-lag(axis))**2).sum(-1)))
    x = np.stack((np.ones_like(turn),weight.sum(-1),time,(d0-.07)*55.,(dist.min(-1)-.067)*65.,
                  predicted,predicted+(1.-predicted)*time,move*15.,speed.max(-1)*12.,
                  length*10.,abs(side)*45.,approach*10.,off,prob*10.,radius/24.,
                  z['ambiguity']*8.,abs(turn)*3.,u[...,4]*3.),-1)
    y = np.stack((orbit*18.,side*45.,turn*3.,z['shift']*10.,s['phase'][...,0],
                  (z['peak']*z['weights']).sum(-1)*1000.),-1)
    even = np.clip(np.concatenate((x,s['even'][...,:16],lag(x[...,:8])),axis=-1),-4.,4.)
    odd = np.clip(np.concatenate((y,s['odd'][...,:11],lag(y),s['phase']),axis=-1),-4.,4.)
    return dict(even=even,odd=odd,phase=s['phase'],risk=z['risk'],inertia=s['inertia'],
                nominal=nominal,paths=paths,delta=s['delta']+z['shift'],radius=radius,prob=prob,
                turn=turn,ambiguity=z['ambiguity'],geometry=x[...,6])


def events(net,s):
    even,odd = s['even'],s['odd']
    x = even@net['shared']
    y = odd@net['signed']
    a,b = np.tanh(x+y),np.tanh(x-y)
    time = np.concatenate((even,abs(odd),(a+b)*.5),axis=-1)
    hit = sigmoid(time@net['contact'])
    early = sigmoid(time@net['preload'])
    onset = np.clip(.65+time@net['clock'],0.,1.5)
    phase = np.stack((hit,early,hit*(1.-early),hit*(onset-.65)*4.,hit*early),axis=-1)
    event = (phase[...,None]*odd[...,None,:9]).reshape(*hit.shape,-1)
    raw = np.concatenate((odd,event,(a-b)*.5),axis=-1)
    return dict(hit=hit,early=early,onset=onset,phase=phase,raw=raw)


def transfer(net,s,e):
    raw = e['raw']
    phase = s['phase']
    physical = np.clip(raw@net['transfer'],-3.,3.)
    increments = (phase[...,1:]+physical)*.001
    base = phase*.001
    shape = (*phase.shape[:2],3,3)
    integrate = prior.prior.integrate
    inc,tail,area = integrate(base[...,0],increments.reshape(shape))
    _,_,original = integrate(base[...,0],base[...,1:].reshape(shape))
    angular = np.clip((area-original)/s['inertia'],-.8,.8)
    # Eight integrals of vertical angular momentum / inertia in body-sweep time.
    bins = np.clip(raw@net['bins'],-.65,.65)
    local = np.clip(bins.sum(-1)-s['turn'],-1.,1.)
    features = np.concatenate((bins*6.,local[...,None]*3.,angular[...,None]*6.,
                               tail*1000.,e['phase']*local[...,None]),axis=-1)
    design = np.concatenate((raw,features,lag(features),np.cumsum(features,axis=1)),axis=-1)
    return dict(inc=inc,bins=bins,local=local,angular=angular,design=design)


def residual(net,s,e,z):
    direct = np.clip(z['design']@net['endpoint'],-.5,.5)
    increment = np.clip(z['design']@net['increment'],-.5,.5)
    uncertainty = s['radius']/24.+s['ambiguity']*3.+e['hit']*(1.-e['hit'])
    # High uncertainty shortens the memory of accumulated orientation corrections.
    keep = .35+.6/(1.+uncertainty**2)
    temporal = []
    carry = 0.
    for j in range(increment.shape[1]):
        carry = keep[:,j]*carry+increment[:,j]
        temporal.append(carry)
    history = np.stack(temporal,1)
    trust = .25+.75/(1.+uncertainty**2)
    return dict(direct=direct,history=history,trust=trust,keep=keep)


def alternatives(s,z,r):
    return np.stack((r['trust']*r['direct'],r['trust']*r['history'],
                     (1.-r['trust'])*np.cumsum(z['angular'],axis=1),
                     (1.-r['trust'])*np.cumsum(z['local'],axis=1)),axis=-1)


def predict(net,s,training=False):
    e = events(net,s)
    z = transfer(net,s,e)
    r = residual(net,s,e,z)
    terms = alternatives(s,z,r)
    h = np.arange(terms.shape[1])
    shift = np.clip((terms*net['gain'][h]).sum(-1),-.32,.32)
    extra = np.concatenate((e['phase'],abs(terms)*4.,abs(z['bins'])*6.,
                            abs(shift[...,None])*6.,abs(z['angular'][...,None])*6.),axis=-1)
    risk = np.concatenate((s['risk'],np.clip(extra,-4.,4.)),axis=-1)
    if training:
        return dict(shift=shift,risk=risk)
    scale = np.exp(np.clip(risk@net['scale'],0.,4.))
    radius = np.minimum(180.,net['quantile'][h]*scale)
    prob = sigmoid(risk@net['classify']+net['offset'][h])
    return dict(**e,**z,**r,terms=terms,shift=shift,risk=risk,radius=radius,prob=prob)


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V102 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if (not all(np.isfinite(v).all() for v in net.values()) or net['gain'].shape!=(4,4)
            or net['quantile'].shape!=(4,) or net['offset'].shape!=(4,)):
        raise ValueError('Malformed V106 weights')
    net['prior'] = prior.load(PARENT)
    return net


def forecast(net,observed,commands,guides,mu,mass,impulse,layout):
    """Return path, yaw change in radians, 90% angular radius in degrees and P(error > 30°)."""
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
    s = signals(net['prior'],np.repeat(observed[None],n,0),pad(commands),pad(guides),props,
                tiles,np.full(n,tiles.shape[1]))
    z = predict(net,s)
    da = z['shift']
    radius,probability = z['radius'],z['prob']
    half = .5*(s['nominal']+da)
    paths = s['paths']
    paths[:,:,0,5],paths[:,:,0,6] = np.sin(half),np.cos(half)
    return [(paths[i,:k],s['delta'][i,:k]+da[i,:k],radius[i,:k],probability[i,:k])
            for i,k in enumerate(map(len,commands))]


def batch(net,*args):
    return [(p,d) for p,d,_,_ in forecast(net,*args)]


def apply(net,observed,commands,guide,mu,mass,impulse,layout):
    return batch(net,observed,[commands],[guide],mu,mass,impulse,layout)[0]
