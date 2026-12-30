"""V142. Estimate friction regime, momentum reversal, recoil and angular error."""
from pathlib import Path

import numpy as np

from focus_lab.tail import logit
from object_lab.observations import digest
from phase_lab import spin as prior
from phase_lab.spin import (PAST, TAIL, MIN_SPIN, history_from, observe, pack,
                            rotate, sigmoid, wrap, yaw, reversed_spin, signals)

DIR = Path(__file__).resolve().parents[1]/'reference/brake/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 32
CONTEXT = 26
FEATURES = prior.FEATURES+9
OUTPUT = 9


def base(parent):
    return prior.base(parent['prior'])


def between(curve):
    """Compare successive peak signs only when both endpoints are resolved."""
    x = curve[...,4]
    valid = abs(x)>MIN_SPIN
    result = np.zeros_like(x,dtype=bool)
    result[:,1:] = valid[:,1:]&valid[:,:-1]&(x[:,1:]*x[:,:-1]<0.)
    return result


def recoil(curve,inertia):
    """Signed angle due to vertical momentum opposing the peak in the next 100 ms."""
    peak = curve[...,4:5]
    x = curve[...,4:]
    opposing = (abs(peak)>MIN_SPIN)&(np.sign(peak)*x < -MIN_SPIN)
    v = np.where(opposing,x,0.)
    area = .0000125*(v[...,1:]+v[...,:-1]).sum(-1)
    return np.degrees(area/inertia).clip(-45.,45.)


def context(o):
    """Only completed camera poses, contact impulses and current property estimates."""
    a = o['even']
    slip = abs(o['odd'][...,2])
    response = a[...,3]/(.1+a[...,5])
    impulse = a[...,5]/(.1+a[...,3])
    extra = np.stack((slip,abs(o['odd'][...,4]),response,impulse,a[...,1]/(.1+a[...,5])),-1)
    x = np.concatenate((a[...,1:8],a[...,9:10],extra),-1)
    mask = o['mask'].astype(float)
    average = (x*mask[...,None]).sum(1)/np.maximum(1.,mask.sum(1,keepdims=True))
    final = x[np.arange(len(mask)),np.maximum(0,mask.sum(1).astype(int)-1)]*mask.any(1,keepdims=True)
    return np.concatenate((final,average),-1)


def normalized(net,state):
    return ((state-net['eye_center'])/net['eye_span']).clip(-4.,4.)


def friction(net,device):
    h = np.tanh(device@net['sensor']+net['sensor_bias'])
    return sigmoid(h@net['regime']+net['regime_bias'])


def physical(s,p,belief):
    prev = p['parent']
    high = np.broadcast_to(belief[:,None],p['prob'].shape)
    peak = (p['angular_peak']*p['angular_mass']).sum(-1)
    guide = wrap(s['guide139']-yaw(p['quaternion']))
    speed = wrap(np.diff(yaw(p['quaternion']),axis=1,prepend=s['initial139']))
    x = np.stack((high,p['reverse_prob'],p['prob']*6.,p['visual_gain'],guide,
                  speed*high,peak*high,p['correction']*3.,p['spread_deg']*.05),-1)
    return np.concatenate((prior.physical(s,prev),x),-1)


def probabilities(net,raw):
    h = raw.shape[1]
    probs = sigmoid(raw[...,:2]/net['temperature']+net['adjust'][:h])
    probs[:,0,1] = 0.
    return probs[...,0],probs[...,1]


def components(s,p,raw,high,reverse,flip):
    low,strong = np.moveaxis(25.*np.tanh(raw[...,2:4]),-1,0)
    turn = low+high[:,None]*(strong-low)
    recoil_deg = 30.*np.tanh(raw[...,4])
    correction = 18.*np.tanh(raw[...,5])
    guide = np.degrees(wrap(s['guide139']-yaw(p['quaternion']))).clip(-40.,40.)
    # Damp accumulated rotation in proportion to the evidence for both high
    # friction and an opposing post-peak momentum. Preserve the sign of yaw.
    steps = wrap(np.diff(yaw(p['quaternion']),axis=1,prepend=s['initial139']))
    drag = -np.cumsum(high[:,None]*reverse*np.degrees(steps),axis=1)
    terms = np.stack((turn,reverse*recoil_deg,flip*correction,
                      18.*np.tanh(raw[...,6]),guide,drag.clip(-45.,45.)),-1)
    return terms,recoil_deg


def risk_features(p,raw,high,reverse,flip):
    belief = np.broadcast_to(high[:,None],flip.shape)
    return np.stack((logit(p['prob']),np.maximum.accumulate(raw[...,7],axis=1),raw[...,8],
                     belief,reverse*(1.-reverse),flip*(1.-flip)),-1)


def predict(net,s,o,parent=None,*,no_high=False,no_reverse=False,no_flip=False):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    state = context(o)
    high = friction(net,normalized(net,state))
    if no_high:
        high = np.full_like(high,float(net['base_rate']))
    raw = prior.recurrent(net,physical(s,p,high),state)
    reverse,flip = probabilities(net,raw)
    if no_reverse:
        reverse = np.zeros_like(reverse)
    if no_flip:
        flip = np.zeros_like(flip)
    terms,opposite = components(s,p,raw,high,reverse,flip)
    h = slice(0,raw.shape[1])
    delta = np.radians((terms*net['gain'][h]).sum(-1).clip(-35.,35.))
    x = (risk_features(p,raw,high,reverse,flip)-net['center'][h])/net['norm'][h]
    risk = sigmoid(x@net['slope']+net['intercept'][h])
    scale = np.sqrt(np.exp(raw[...,8].clip(0.,5.))*(1.+p['scale']))
    spread = np.hypot(p['spread_deg'],np.sqrt(reverse*(1.-reverse))*opposite*net['gain'][h,1])
    return dict(p,parent=p,raw=raw,terms=terms,quaternion=rotate(p['quaternion'],delta),
                correction=delta,shift=p['shift']+delta,reverse_prob=reverse,switch_prob=flip,
                high_prob=np.broadcast_to(high[:,None],risk.shape),recoil_deg=opposite*reverse,
                prob=risk,scale=scale,radius=np.minimum(180.,scale*net['quantile'][h]),spread_deg=spread)


def detail(z,i,k=0):
    return dict(prior.detail(z,i,k),high_prob=float(z['high_prob'][i,k]),
                recoil_deg=float(z['recoil_deg'][i,k]))


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('Changed V139 parent')
        net = {k:z[k] for k in z.files if k!='parent'}
    shapes = dict(sensor=(CONTEXT,12),sensor_bias=(12,),regime=(12,),regime_bias=(),base_rate=(),
                  body_center=(FEATURES,),body_span=(FEATURES,),eye_center=(CONTEXT,),
                  eye_span=(CONTEXT,),eye=(CONTEXT,WIDTH),eye_bias=(WIDTH,),
                  input=(FEATURES,WIDTH),memory=(WIDTH,WIDTH),bias=(WIDTH,),
                  readout=(WIDTH,OUTPUT),offset=(OUTPUT,),temperature=(2,),adjust=(4,2),
                  center=(4,6),norm=(4,6),gain=(4,6),slope=(6,),intercept=(4,),quantile=(4,))
    if (net.keys()!=shapes.keys() or any(net[k].shape!=shape or not np.isfinite(net[k]).all()
            for k,shape in shapes.items()) or any(net[k].min()<=0. for k in
            ('body_span','eye_span','temperature','norm','quantile'))):
        raise ValueError('Malformed V142 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net


def forecast(net,observed,commands,guides,mu,mass,impulse,layout,history=None,*,details=None,nospin=False):
    """V139-compatible causal queues, plus first-command detail if requested."""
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
