"""V102. A sign-conditioned mixture over two balanced angular momentum profiles."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from tandem_lab import spin as prior
from tandem_lab.spin import yaw,wrap,TAIL,ALPHA


DIR = Path(__file__).resolve().parents[1]/'reference/vector/world'
PARENT = prior.DIR/'weights.npz'
SIGNS = np.array([1.,-1.])
MIN_SPIN = .02  # mN m s. Only score direction where the measured spin is resolved.


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-20.,20.)))


def signals(parent,obs,u,guide,props,tiles,count):
    s = prior.signals(parent['prior'],obs,u,guide,props,tiles,count)
    z = prior.transfer(parent,s)
    da = prior.correction(parent,z)
    phase = np.concatenate((z['peak'][...,None],z['inc'].reshape(*da.shape,9)),-1)*1000.
    odd = np.clip(np.concatenate((z['x'],phase),axis=-1),-4.,4.)
    # First 28 shared V95 context values, followed by V98 transfer indicators.
    even = np.concatenate((z['risk'][...,:28],z['risk'][...,-14:],abs(phase)),axis=-1)
    return dict(odd=odd,even=even,phase=phase,risk=z['risk'],inertia=s['inertia'],
                nominal=s['nominal']+da,paths=s['paths'],delta=s['delta']+da)


def features(net,s):
    """Treat a reflected negative-spin stroke as a positive-spin training example."""
    odd,even = s['odd'],s['even']
    x = odd@net['signed']
    y = even@net['shared']
    hidden = np.tanh(y[...,None,:]+SIGNS[:,None]*x[...,None,:])
    sign = np.concatenate((odd,(hidden[...,0,:]-hidden[...,1,:])*.5),-1)
    common = np.broadcast_to(even[...,None,:],(*even.shape[:-1],2,even.shape[-1]))
    branches = np.concatenate((common,odd[...,None,:]*SIGNS[:,None],hidden),-1)
    return sign,branches


def hypotheses(net,s):
    signed,branches = features(net,s)
    logit = signed@net['sign']
    p = sigmoid(net['temperature']*logit)
    weights = np.stack((p,1.-p),axis=-1)
    raw = branches@net['profiles']
    # Each profile is in the canonical positive frame before restoring its sign.
    peak = np.clip(raw[...,0],.001,4.)*SIGNS*.001
    inc = np.clip(raw[...,1:10],-5.,5.)*SIGNS[:,None]*.001
    changes,tail,area = prior.integrate(peak,inc.reshape(*peak.shape,3,3))
    q = s['phase']*.001
    _,_,base = prior.integrate(q[...,0],q[...,1:].reshape(*q.shape[:2],3,3))
    physical = np.clip((area-base[...,None])/s['inertia'][...,None],-1.,1.)
    learned = np.clip(raw[...,10]*SIGNS,-1.,1.)
    return dict(weights=weights,peak=peak,inc=changes,tail=tail,physical=physical,learned=learned)


def angles(h,mix):
    """Use the V98 heading as a local angular origin. Both offsets are within one radian."""
    offsets = mix*h['physical']+(1.-mix)*h['learned']
    mean = (h['weights']*offsets).sum(-1)
    variance = (h['weights']*(offsets-mean[...,None])**2).sum(-1)
    return offsets,mean,variance


def predict(net,s):
    h = hypotheses(net,s)
    steps = s['nominal'].shape[1]
    offsets,mean,var = angles(h,net['mix'][:steps,None])
    shift = np.clip(net['gain'][:steps]*mean,-.32,.32)
    p = h['weights'][...,0]
    peak = h['peak']*1000.
    ambiguity = np.sqrt(var)
    extra = np.stack((4.*p*(1.-p),abs(mean)*5.,ambiguity*4.,np.sqrt(np.cumsum(var,axis=1))*3.,
                      peak[...,0]-peak[...,1],abs((peak*h['weights']).sum(-1)),
                      abs(offsets[...,0]-offsets[...,1])*2.,
                      abs(h['physical']-h['learned']).sum(-1),
                      abs(p-sigmoid(3.*s['phase'][...,0]))*3.),axis=-1)
    risk = np.concatenate((s['risk'],np.clip(extra,0.,5.)),axis=-1)
    return dict(**h,offsets=offsets,shift=shift,risk=risk,ambiguity=ambiguity)


def intervals(net,z):
    h = np.arange(z['shift'].shape[1])
    scale = np.exp(np.clip(z['risk']@net['scale'],0.,4.))
    radius = np.minimum(180.,net['quantile'][h]*scale)
    prob = sigmoid(z['risk']@net['classify']+net['offset'][h])
    return radius,prob


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V98 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if (not all(np.isfinite(x).all() for x in net.values()) or
            any(net[k].shape!=(4,) for k in ('quantile','gain','mix','offset'))):
        raise ValueError('Malformed V102 checkpoint')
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
    radius,probability = intervals(net,z)
    half = .5*(s['nominal']+da)
    paths = s['paths']
    paths[:,:,0,5],paths[:,:,0,6] = np.sin(half),np.cos(half)
    return [(paths[i,:k],s['delta'][i,:k]+da[i,:k],radius[i,:k],probability[i,:k])
            for i,k in enumerate(map(len,commands))]


def batch(net,*args):
    return [(p,d) for p,d,_,_ in forecast(net,*args)]


def apply(net,observed,commands,guide,mu,mass,impulse,layout):
    return batch(net,observed,[commands],[guide],mu,mass,impulse,layout)[0]
