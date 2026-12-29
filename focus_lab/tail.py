"""V131. Recurrent residual, shock memory and calibrated rotation exceedance."""
from pathlib import Path

import numpy as np

from descent_lab import spin as prior
from descent_lab.spin import (TAIL, LEVELS, ALPHA, observe, pack, PAST, history_from,
                              rotate, yaw, wrap, signals, sigmoid)
from object_lab.observations import digest

DIR = Path(__file__).resolve().parents[1]/'reference/focus/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 32
FEATURES = 100


def shock(s,p):
    """Measured past and nominally predicted changes, available before a push."""
    curve = p['angular'][...,0,2]
    peak = curve[...,4]
    change = s['turn'] + np.diff(p['shift'],axis=1,prepend=0.)
    sign = np.sign(peak)
    falling = (curve[...,4]-curve[...,6])*sign
    reversal = np.maximum(0.,-sign*curve[...,5:].mean(-1))
    transfer = p['angular'][...,5,1:,2].sum(-1) - p['angular'][...,3,1:,2].sum(-1)
    impact = np.abs(curve[...,5]-curve[...,3])
    return np.stack((change,abs(change),peak,falling,reversal,transfer,impact,
                     s['hit'],s['onset'],s['early'],p['spread_deg']*.05,p['prob']*5.,
                     p['correction']*5.,p['mass'][...,2]-p['mass'][...,0],
                     (p['parent']['prob']-p['prob'])*5.),axis=-1)


def features(s,o,p):
    z = shock(s,p)
    # Pack repeats the final prefix sample. Mask missing history explicitly.
    last = np.concatenate((o['odd'][:,-1],o['even'][:,-1]),-1)
    past = np.where(o['mask'].any(-1,keepdims=True),last,0.)
    hist = np.broadcast_to(past[:,None],(*z.shape[:2],past.shape[-1]))
    accum = np.maximum.accumulate(abs(z[...,:7]),axis=1)
    x = np.concatenate((z,accum,s['strike'],s['sweep'],s['odd'][...,:8],
                        s['even'][...,:11],hist),-1)
    return np.clip(x,-5.,5.)


def recurrent(net,x):
    v = np.clip((x-net['mean'])/net['scale'],-4.,4.)@net['input']+net['bias']
    state = np.zeros((len(v),WIDTH))
    out = []
    for j in range(v.shape[1]):
        state = np.tanh(v[:,j]+state@net['memory'])
        out.append(state)
    return np.stack(out,1)@net['out']+net['offset']


def components(raw,p,s):
    # The current endpoint, accumulated increments and predicted torque arm use horizon-specific gains.
    step = 12.*np.tanh(raw[...,1])
    torque = np.cumsum(s['strike'][...,4]*8.,axis=1)
    return np.stack((20.*np.tanh(raw[...,0]),np.cumsum(step,axis=1),
                     torque.clip(-40.,40.)),axis=-1)


def logit(p):
    q = np.clip(p,1.e-6,1.-1.e-6)
    return np.log(q/(1.-q))


def predictors(raw,p):
    # A cumulative maximum allows a violent early turn to influence later risk.
    return np.stack((raw[...,2],logit(p['prob']),logit(p['parent']['prob']),
                     np.maximum.accumulate(raw[...,2],axis=1),
                     np.log1p(p['spread_deg']),raw[...,3]),-1)


def predict(net,s,o,parent=None,nospin=False):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    if nospin:
        return p
    raw = recurrent(net,features(s,o,p))
    h = slice(0,raw.shape[1])
    terms = components(raw,p,s)
    shift = np.radians(np.clip((terms*net['gain'][h]).sum(-1),-30.,30.))
    z = (predictors(raw,p)-net['center'][h])/net['norm'][h]
    risk = sigmoid(z@net['slope']+net['intercept'][h])
    scale = np.exp(raw[...,3].clip(0.,4.))
    spread = np.sqrt(scale*(1.+p['scale']))
    radius = np.minimum(180.,net['quantile'][h]*spread)
    return dict(parent=p,quaternion=rotate(p['quaternion'],shift),correction=shift,
                shift=p['shift']+shift,raw=raw,terms=terms,prob=risk,radius=radius,
                scale=spread,angular=p['angular'],tilt=p['tilt'],tilt_prob=p['tilt_prob'],
                turns_deg=p['turns_deg'],mass=p['mass'],spread_deg=p['spread_deg'])


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V127 model changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    shapes = dict(mean=(FEATURES,),scale=(FEATURES,),input=(FEATURES,WIDTH),
                  memory=(WIDTH,WIDTH),bias=(WIDTH,),out=(WIDTH,4),offset=(4,),
                  center=(4,6),norm=(4,6),gain=(4,3),slope=(6,),intercept=(4,),quantile=(4,))
    if (net.keys()!=shapes.keys() or any(net[k].shape!=shape or not np.isfinite(net[k]).all()
            for k,shape in shapes.items()) or any(net[k].min()<=0. for k in ('scale','norm','quantile'))):
        raise ValueError('Malformed V131 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net


def detail(z,i,k=0):
    return prior.detail(z,i,k)


def forecast(net,observed,commands,guides,mu,mass,impulse,layout,history=None,*,details=None,nospin=False):
    """V127-compatible causal queues, plus first-command detail if requested."""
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
    s = signals(parent['prior']['prior']['prior']['prior']['prior'],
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
