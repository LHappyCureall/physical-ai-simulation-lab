"""V135. Recursive visual conditioning and signed physical spin profiles for verified pushes."""
from pathlib import Path

import numpy as np

from focus_lab import tail as prior
from focus_lab.tail import (history_from, rotate, yaw, wrap, sigmoid, pack, observe, signals,
                            TAIL, PAST)
from object_lab.observations import digest
from rescue_lab.spin import integral
from vector_lab.spin import MIN_SPIN

DIR = Path(__file__).resolve().parents[1]/'reference/pivot/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 32
FEATURES = 35+7+15+9+5
VISUAL = 17
OUTPUT = 36


def physical(s,p):
    """The future stream uses the guide and contact predictions only."""
    profile = p['angular'][...,0,2]
    delta = integral(profile)/s['inertia']-s['turn']
    terms = np.stack((p['prob']*6.,p['shift']*3.,delta,s['geometry'],s['turn']),-1)
    return np.clip(np.concatenate((s['sweep'],s['strike'],prior.shock(s,p),profile,terms),-1),-6.,6.)


def visual(o):
    """Each accepted RGB-D pose change and paddle impulse updates a shared belief."""
    return np.concatenate((o['odd'],o['even']),-1)


def rnn(net,x,o,*,blind=False):
    def scale(a,k):
        return np.clip((a-net[k+'_center'])/net[k+'_span'],-5.,5.)
    body = scale(x,'body')@net['input']+net['bias']
    state = np.zeros((len(x),WIDTH))
    if not blind:
        frames = scale(visual(o),'eye')@net['eye']+net['eye_bias']
        for j in range(frames.shape[1]):
            after = np.tanh(frames[:,j]+state@net['feedback'])
            state = np.where(o['mask'][:,j,None],after,state)
    out = []
    for j in range(body.shape[1]):
        state = np.tanh(body[:,j]+state@net['memory'])
        out.append(state)
    return np.stack(out,1)@net['readout']+net['offset']


def hypotheses(raw,p,inertia,temp):
    logits = raw[...,:3]/temp
    mass = np.exp(logits-logits.max(-1,keepdims=True))
    mass /= mass.sum(-1,keepdims=True)
    curves = raw[...,3:30].reshape(*raw.shape[:2],3,9).clip(-6.,6.)
    a,b,c = np.moveaxis(curves[...,4],-1,0)
    curves[...,4] = np.stack((-MIN_SPIN-np.logaddexp(0.,a),MIN_SPIN*np.tanh(b),
                               MIN_SPIN+np.logaddexp(0.,c)),-1)
    # Differential rotation relative to the inherited dynamic profile. The old
    # endpoint already contains a nominal turn, so do not integrate that twice.
    base = integral(p['angular'][...,0,2])
    diff = (integral(curves)-base[...,None])/inertia[...,None]
    correction = np.degrees(diff).clip(-45.,45.)
    yaw_deg = 14.*np.tanh(raw[...,30:33])+.25*correction
    avg = (mass*yaw_deg).sum(-1)
    sigma = np.sqrt((mass*(yaw_deg-avg[...,None])**2).sum(-1))
    terms = np.stack((20.*np.tanh(raw[...,33]),np.cumsum(avg,axis=1),
                      np.cumsum((mass*correction).sum(-1),axis=1),
                      -np.degrees(p['correction'])),-1)
    return dict(angular_mass=mass,angular_curves=curves,angular_peak=curves[...,4],
                angular_yaw_deg=yaw_deg,sigma=sigma,terms=terms)


def risk_features(p,raw,sigma):
    risk = raw[...,34]
    return np.stack((prior.logit(p['prob']),risk,np.maximum.accumulate(risk,axis=1),
                     np.log1p(sigma),np.log1p(p['spread_deg']),raw[...,35]),-1)


def predict(net,s,o,parent=None,*,blind=False):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    raw = rnn(net,physical(s,p),o,blind=blind)
    h = slice(0,raw.shape[1])
    z = hypotheses(raw,p,s['inertia'],net['temperature'])
    delta = np.radians((z['terms']*net['gain'][h]).sum(-1).clip(-30.,30.))
    x = (risk_features(p,raw,z['sigma'])-net['center'][h])/net['norm'][h]
    risk = sigmoid(x@net['slope']+net['intercept'][h])
    scale = np.sqrt(np.exp(raw[...,35].clip(0.,5.))*(1.+p['scale']))
    radius = np.minimum(180.,scale*net['quantile'][h])
    return dict(**z,parent=p,raw=raw,quaternion=rotate(p['quaternion'],delta),correction=delta,
                shift=p['shift']+delta,prob=risk,radius=radius,scale=scale,tilt=p['tilt'],
                tilt_prob=p['tilt_prob'],mass=p['mass'],turns_deg=p['turns_deg'],
                spread_deg=np.hypot(p['spread_deg'],z['sigma']))


def detail(z,i,k=0):
    record = prior.detail(z,i,k)
    for field in ('angular_mass','angular_peak','angular_yaw_deg'):
        record[field] = z[field][i,k].tolist()
    return record


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('Changed V131 parent')
        net = {k:z[k] for k in z.files if k!='parent'}
    shapes = dict(body_center=(FEATURES,),body_span=(FEATURES,),eye_center=(VISUAL,),
                  eye_span=(VISUAL,),eye=(VISUAL,WIDTH),feedback=(WIDTH,WIDTH),eye_bias=(WIDTH,),
                  input=(FEATURES,WIDTH),memory=(WIDTH,WIDTH),bias=(WIDTH,),
                  readout=(WIDTH,OUTPUT),offset=(OUTPUT,),temperature=(),
                  center=(4,6),norm=(4,6),gain=(4,4),slope=(6,),intercept=(4,),quantile=(4,))
    if (net.keys()!=shapes.keys() or any(net[k].shape!=shape or not np.isfinite(net[k]).all()
            for k,shape in shapes.items()) or any(net[k].min()<=0. for k in
            ('body_span','eye_span','temperature','norm','quantile'))):
        raise ValueError('Malformed V135 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net


def base(net):
    for _ in range(6):
        net = net['prior']
    return net


def forecast(net,observed,commands,guides,mu,mass,impulse,layout,history=None,*,details=None,nospin=False):
    """V131-compatible causal queues, plus first-command detail if requested."""
    if nospin:
        return prior.forecast(net['prior'],observed,commands,guides,mu,mass,impulse,layout,
                              history=history,details=details)
    if len(commands)!=len(guides) or any(len(c)!=len(g) or not 1<=len(c)<=4
                                        for c,g in zip(commands,guides)):
        raise ValueError('Expected one to four commands per path')
    if not len(commands):
        return []
    n,h = len(commands),max(map(len,commands))
    def pad(rows):
        if h==1:
            return np.asarray(rows)
        return np.stack([np.asarray(r)[np.minimum(np.arange(h),len(r)-1)] for r in rows])
    props = np.tile([mu,mass,impulse],(n,1))
    tiles = np.repeat(np.asarray(layout[0])[None],n,0)
    parent = net['prior']
    s = signals(base(parent),
                np.repeat(observed[None],n,0),pad(commands),pad(guides),props,tiles,
                np.full(n,tiles.shape[1]))
    one = observe(*pack(history,observed),props[:1])
    o = {k:np.broadcast_to(v,(n,*v.shape[1:])) for k,v in one.items()}
    z = predict(net,s,o)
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
