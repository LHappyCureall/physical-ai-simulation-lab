"""V139. Identify reversals around peak angular speed and assimilate noisy pose increments."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from pivot_lab import spin as prior
from pivot_lab.spin import PAST, TAIL, MIN_SPIN, history_from, observe, pack, rotate, sigmoid, wrap, yaw

DIR = Path(__file__).resolve().parents[1]/'reference/phase/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 40
FEATURES = prior.FEATURES+12
CONTEXT = 11
RESPONSE = 4*7
OUTPUT = 6


def base(parent):
    return prior.base(parent['prior'])


def signals(parent, obs, u, guide, props, tiles, count):
    s = prior.signals(parent,obs,u,guide,props,tiles,count)
    s['guide139'] = yaw(guide[:,:,0])
    s['initial139'] = yaw(obs[:,0,None])
    return s


def reversed_spin(curve):
    """Direction change above the dead band in the 100 ms following peak speed."""
    peak = curve[...,4]
    after = (curve[...,5:]*np.sign(peak)[...,None]).min(-1)
    return (abs(peak)>MIN_SPIN)&(after < -MIN_SPIN)


def response(o):
    # Estimate expected rotation *without* the measured target rotation. These
    # terms use lateral travel, lever, impulse and neighboring pose changes.
    signed = o['odd'][...,[2,3,4,5]].clip(-3.,3.)
    size = o['even'][...,[0,2,3,4,5,8,9]].clip(0.,3.)
    return (signed[...,None]*size[...,None,:]).reshape(*signed.shape[:2],RESPONSE)


def filter_state(net,o,*,ungated=False):
    """Robust recursive correction from completed commands and camera poses only."""
    expected = (response(o)@net['response']).clip(-np.pi,np.pi)
    target = o['odd'][...,0]
    state = np.zeros((len(target),CONTEXT))
    for i in range(target.shape[1]):
        # Bias is a decaying estimate of unmodeled turn. Bound a single bad
        # observation's influence even for turns close to the wraparound.
        bias = .55*state[:,0]
        innovation = wrap(target[:,i]-expected[:,i]-bias)
        gain = np.ones_like(bias) if ungated else 1./np.hypot(1.,innovation/net['cutoff'])
        update = innovation*gain
        x = np.column_stack((bias+.6*update,expected[:,i]+bias+update,update,gain,
                             .65*state[:,4]+.35*abs(update),abs(expected[:,i]),
                             o['odd'][:,i,2:5],o['even'][:,i,3],o['even'][:,i,5]))
        state = np.where(o['mask'][:,i,None],x,state)
    return state


def physical(s,p):
    peak = (p['angular_mass']*p['angular_peak']).sum(-1)
    heading = yaw(p['quaternion'])
    delta = wrap(np.diff(heading,axis=1,prepend=s['initial139']))
    earlier = np.concatenate((np.zeros_like(peak[:,:1]),peak[:,:-1]),axis=1)
    terms = np.stack((peak,delta,peak*earlier,wrap(s['guide139']-heading),
                      p['prob']*6.,p['sigma']*.1),-1)
    return np.concatenate((prior.physical(s,p['parent']),p['angular_mass'],p['angular_peak'],terms),-1)


def recurrent(net,x,state):
    def scale(v,k):
        return ((v-net[k+'_center'])/net[k+'_span']).clip(-5.,5.)
    v = scale(x,'body')@net['input']+net['bias']
    h = np.tanh(scale(state,'eye')@net['eye']+net['eye_bias'])
    rows = []
    for j in range(x.shape[1]):
        h = np.tanh(v[:,j]+h@net['memory'])
        rows.append(h)
    return np.stack(rows,1)@net['readout']+net['offset']


def inputs(s,p,raw,reverse):
    change = 25.*np.tanh(raw[...,1:3])
    mixing = change[...,0]+(change[...,1]-change[...,0])*reverse
    direct = 20.*np.tanh(raw[...,3])
    guide = np.degrees(wrap(s['guide139']-yaw(p['quaternion']))).clip(-60.,60.)
    return np.stack((mixing,direct,guide,-np.degrees(p['shift'])),-1)


def risk_features(p,raw,reverse):
    logit = prior.prior.logit
    return np.stack((logit(p['prob']),raw[...,4],np.maximum.accumulate(raw[...,4],axis=1),
                     raw[...,5],reverse*(1.-reverse),np.log1p(p['spread_deg'])),-1)


def predict(net,s,o,parent=None,*,blind=False,ungated=False,no_reverse=False):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    state = filter_state(net,o,ungated=ungated)
    if blind:
        state = np.broadcast_to(net['eye_center'],state.shape)
    raw = recurrent(net,physical(s,p),state)
    h = slice(0,raw.shape[1])
    reverse = sigmoid(raw[...,0]/net['temperature']+net['adjust'][h])
    if no_reverse:
        reverse = np.zeros_like(reverse)
    terms = inputs(s,p,raw,reverse)
    delta = np.radians((terms*net['gain'][h]).sum(-1).clip(-40.,40.))
    x = (risk_features(p,raw,reverse)-net['center'][h])/net['norm'][h]
    risk = sigmoid(x@net['slope']+net['intercept'][h])
    scale = np.sqrt(np.exp(raw[...,5].clip(0.,5.))*(1.+p['scale']))
    width = abs(np.tanh(raw[...,1])-np.tanh(raw[...,2]))*25.*net['gain'][h,0]
    return dict(p,parent=p,raw=raw,terms=terms,quaternion=rotate(p['quaternion'],delta),
                correction=delta,shift=p['shift']+delta,reverse_prob=reverse,
                visual_gain=np.broadcast_to(state[:,3:4],reverse.shape),
                prob=risk,scale=scale,radius=np.minimum(180.,scale*net['quantile'][h]),
                spread_deg=np.hypot(p['spread_deg'],width*np.sqrt(reverse*(1.-reverse))))


def detail(z,i,k=0):
    return dict(prior.detail(z,i,k),reverse_prob=float(z['reverse_prob'][i,k]),
                visual_gain=float(z['visual_gain'][i,k]))


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('Changed V135 parent')
        net = {k:z[k] for k in z.files if k!='parent'}
    shapes = dict(response=(RESPONSE,),cutoff=(),body_center=(FEATURES,),body_span=(FEATURES,),
                  eye_center=(CONTEXT,),eye_span=(CONTEXT,),eye=(CONTEXT,WIDTH),eye_bias=(WIDTH,),
                  input=(FEATURES,WIDTH),memory=(WIDTH,WIDTH),bias=(WIDTH,),
                  readout=(WIDTH,OUTPUT),offset=(OUTPUT,),temperature=(),adjust=(4,),
                  center=(4,6),norm=(4,6),gain=(4,4),slope=(6,),intercept=(4,),quantile=(4,))
    if (net.keys()!=shapes.keys() or any(net[k].shape!=shape or not np.isfinite(net[k]).all()
            for k,shape in shapes.items()) or any(net[k].min()<=0. for k in
            ('cutoff','body_span','eye_span','temperature','norm','quantile'))):
        raise ValueError('Malformed V139 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net


def forecast(net,observed,commands,guides,mu,mass,impulse,layout,history=None,*,details=None,nospin=False):
    """V135-compatible causal queues, plus first-command detail if requested."""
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
