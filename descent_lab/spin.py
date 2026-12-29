"""V127. Causal signed yaw hypotheses and ordinal body-tilt risk for verified queues."""
from pathlib import Path

import numpy as np

from guard_lab import spin as prior
from guard_lab.spin import (LEVELS,TAIL,PAST,ALPHA,CLOCK,MIN_SPIN,rotate,yaw,wrap,sigmoid,
                            history_from,observe,pack,signals)
from object_lab.observations import digest

DIR = Path(__file__).resolve().parents[1]/'reference/descent/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 48
CENTER = 5.  # degrees on either side of the V123 heading


def features(s,p):
    before = prior.features(s,p['parent'])
    correction = np.stack((p['correction']*10.,p['shift']*4.,p['gate'],p['prob']*8.),-1)
    return np.clip(np.concatenate((before,p['raw'],correction),-1),-6.,6.)


def recurrent(net,x):
    inp = np.clip((x-net['mean'])/net['scale'],-4.,4.)@net['input']+net['bias']
    state = np.zeros((len(x),WIDTH))
    seq = []
    for j in range(x.shape[1]):
        state = np.tanh(inp[:,j]+state@net['memory'])
        seq.append(state)
    return np.stack(seq,1)@net['out']+net['offset']


def mixture(raw,temp):
    """Left, central, right yaw residuals, with positive conditional Laplace scales."""
    logits = raw[...,:3]/temp[None,:,None]
    mass = np.exp(logits-logits.max(-1,keepdims=True))
    mass /= mass.sum(-1,keepdims=True)
    turn = np.stack((-CENTER-175.*sigmoid(raw[...,3]),CENTER*np.tanh(raw[...,4]),
                     CENTER+175.*sigmoid(raw[...,5])),-1)
    width = .25+np.exp(np.clip(raw[...,6:9],-3.,4.))
    avg = (mass*turn).sum(-1)
    spread = np.sqrt((mass*((turn-avg[...,None])**2+2.*width**2)).sum(-1))
    return mass,turn,width,spread


def tail_mass(mass,turn,width,point):
    """Mixture probability of residuals outside the non-wrapped +/-30 degree interval."""
    def cdf(d):
        q = .5*np.exp(-abs(d)/width)
        return np.where(d<0.,q,1.-q)
    d = point[...,None]-turn
    return np.clip(np.sum(mass*(cdf(d-TAIL)+cdf(-d-TAIL)),axis=-1),1.e-6,1.-1.e-6)


def predict(net,s,o,parent=None,nospin=False):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    y = recurrent(net,features(s,p))
    j = slice(0,y.shape[1])
    mass,turn,width,spread = mixture(y,net['temperature'][j])
    # The central expert is robust to a rare but very large signed correction.
    # Bounded asymmetry can still shift the point estimate away from that mode.
    terms = np.stack((turn[...,1],(mass*turn.clip(-40.,40.)).sum(-1),
                      -np.degrees(p['correction'])),-1)
    point = np.clip((terms*net['gain'][j]).sum(-1),-30.,30.)
    pred = tail_mass(mass,turn,width,point)
    raw = np.log(pred/(1.-pred))
    prob = sigmoid(raw*net['slope'][j]+net['tail_bias'][j])
    prob = prob*net['blend'][j]+p['prob']*(1.-net['blend'][j])
    scale = np.sqrt((1.+spread)*(1.+p['scale']))
    radius = np.minimum(180.,scale*net['quantile'][j])
    correction = np.radians(point)
    if nospin:
        correction,prob,radius = np.zeros_like(correction),p['prob'],p['radius']
    # Keep inherited sparse-event predictions available alongside the new head.
    ordinal = y[...,9:].reshape(*y.shape[:2],3,3)
    tip = sigmoid(ordinal+net['tilt_bias'])
    mix = net['tilt_blend']
    tilt_prob = np.minimum.accumulate(mix*tip+(1.-mix)*p['tilt_prob'],axis=-1)
    tilt = net['angles'][0]+tilt_prob@np.diff(net['angles'])
    return dict(parent=p,quaternion=rotate(p['quaternion'],correction),
                shift=p['shift']+correction,correction=correction,
                mass=mass,turns_deg=turn,width=width,spread_deg=spread,
                terms=terms,radius=radius,prob=prob,tilt_prob=tilt_prob,tilt=tilt,
                scale=scale,raw=y,tail_logit=raw,angular=p['angular'])


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V123 model changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if (not all(np.isfinite(v).all() for v in net.values()) or
            net['gain'].shape!=(4,3) or net['memory'].shape!=(WIDTH,WIDTH)
            or net['out'].shape!=(WIDTH,18) or np.min(net['scale'])<=0.
            or net['input'].shape!=(len(net['scale']),WIDTH)
            or net['mean'].shape!=net['scale'].shape or net['bias'].shape!=(WIDTH,)
            or net['offset'].shape!=(18,) or net['tilt_bias'].shape!=(3,)
            or any(net[k].shape!=(4,) for k in ('temperature','quantile','slope','tail_bias','blend','angles'))
            or any(net[k].min()<=0. for k in ('quantile','slope','temperature'))
            or any(net[k].min()<0. or net[k].max()>1. for k in ('blend','tilt_blend'))):
        raise ValueError('Malformed V127 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net


def detail(z,i,k=0):
    return {name:z[name][i,k].tolist() for name in
            ('tilt_prob','tilt','prob','radius','mass','turns_deg','spread_deg')}


def forecast(net,observed,commands,guides,mu,mass,impulse,layout,history=None,*,details=None,nospin=False):
    """Return V123-compatible queues and optionally append one first-contact record per queue."""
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
    s = signals(net['prior']['prior']['prior']['prior']['prior'],
                np.repeat(observed[None],n,0),pad(commands),pad(guides),props,tiles,
                np.full(n,tiles.shape[1]))
    one = observe(*pack(history,observed),props[:1])
    o = {k:np.broadcast_to(v,(n,*v.shape[1:])) for k,v in one.items()}
    z = predict(net,s,o,nospin=nospin)
    if details is not None:
        details.extend(detail(z,i) for i in range(n))
    paths = s['paths']
    paths[:,:,0,3:] = z['quaternion']
    return [(paths[i,:k],s['delta'][i,:k]+z['shift'][i,:k],z['radius'][i,:k],z['prob'][i,:k])
            for i,k in enumerate(map(len,commands))]


def risks(net,*args,**kwargs):
    details = []
    forecast(net,*args,**kwargs,details=details)
    return details


def batch(net,*args,**kwargs):
    return [(p,d) for p,d,_,_ in forecast(net,*args,**kwargs)]


def apply(net,observed,commands,guide,mu,mass,impulse,layout,history=None):
    return batch(net,observed,[commands],[guide],mu,mass,impulse,layout,history)[0]
