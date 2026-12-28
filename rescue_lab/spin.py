"""V111. Estimate past spin from completed RGB-D strokes and predict a continuous profile."""
from pathlib import Path

import numpy as np

from anchor_lab import spin as prior
from anchor_lab.spin import yaw,wrap,TAIL,ALPHA,sigmoid
from object_lab.observations import digest


DIR = Path(__file__).resolve().parents[1]/'reference/rescue/world'
PARENT = prior.DIR/'weights.npz'
CLOCK = np.arange(-4,5)*.025
PAST = ('past','moves','seen','impulses','completed')


def history_from(poses,actions,hand,ticks,k):
    """Reconstruct the planner's measured prefix, never a planned future pose."""
    return [(poses[j],actions[j],poses[j+1],float(hand[ticks[j]:ticks[j+1]].sum(dtype=float)))
            for j in range(k)]


def pack(history,observed):
    if history is None or not len(history):
        return (np.tile(observed,(1,4,1,1)),np.zeros((1,4,5)),np.tile(observed,(1,4,1,1)),
                np.zeros((1,4)),np.zeros(1,dtype=int))
    n = len(history)
    if n>4:
        raise ValueError('Expected at most four completed actions')
    before,u,after,imp = [np.asarray(col,dtype=float) for col in zip(*history,strict=True)]
    if (before.shape!=(n,3,7) or after.shape!=before.shape or u.shape!=(n,5) or
            imp.shape!=(n,) or not all(np.isfinite(v).all() for v in (before,u,after,imp))):
        raise ValueError('Invalid feedback measurements')
    ix = np.minimum(np.arange(4),n-1)
    return before[ix][None],u[ix][None],after[ix][None],imp[ix][None],np.array([n])


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def observe(past,moves,seen,impulses,completed,props):
    """Fit the signed maximum-speed momentum from pose changes and tool impulses."""
    step = moves[...,2:4]-moves[...,:2]
    length = np.linalg.norm(step,axis=-1)
    axis = step/np.maximum(length[...,None],.001)
    arm = moves[...,:2]-past[:,:,0,:2]
    motion = seen[...,:2]-past[...,:2]
    side = cross(arm,axis)
    turn = wrap(yaw(seen)-yaw(past))
    target = turn[...,0]
    slip = cross(axis,motion[...,0,:])
    dist = np.linalg.norm(motion,axis=-1)
    lever = side*impulses*1000.
    odd = np.stack((target,np.tanh(target*8.),slip*30.,np.tanh(lever*.5),
                    turn[...,1:].sum(-1),side*20.,lever*.2),-1)
    common = np.stack((np.ones_like(target),abs(target),length*10.,dist[...,0]*20.,
                       dist[...,1:].sum(-1)*40.,impulses*5.,abs(slip)*20.,abs(side)*20.,
                       np.broadcast_to(props[:,1:2]*5.,target.shape),
                       np.broadcast_to(props[:,:1]*3.,target.shape)),-1)
    valid = np.arange(4)<completed[:,None]
    raw = (np.clip(odd,-3.,3.)[...,None]*np.clip(common,0.,3.)[...,None,:])
    return dict(x=raw.reshape(*target.shape,-1),mask=valid,odd=odd,even=common)


def estimate(net,o):
    """A recency-weighted state with one update after each completed stroke."""
    peak = np.clip(o['x']@net['sensor'],-4.,4.)*o['mask']
    age = o['mask'].sum(-1,keepdims=True)-1-np.arange(4)
    w = .50**age*o['mask']
    w = w/np.maximum(w.sum(-1,keepdims=True),1.)
    def pool(x):
        return (x*w[...,None]).sum(1)
    last = ((age==0)*peak).sum(-1)
    context = pool(np.stack((peak,abs(peak),peak**2),-1))
    signed = np.column_stack((last,context[:,0],pool(o['odd'])))
    shared = np.column_stack((abs(last),context[:,1:],pool(o['even']),o['mask'].sum(-1)*.25))
    return dict(peak=peak,odd=np.clip(signed,-4.,4.),even=np.clip(shared,0.,4.))


def signals(parent,obs,u,guide,props,tiles,count):
    s = prior.signals(parent['prior'],obs,u,guide,props,tiles,count)
    z = prior.predict(parent,s)
    nominal = s['nominal']+z['shift']
    turn = wrap(np.diff(nominal,axis=1,prepend=yaw(obs[:,0,None])))
    even = np.concatenate((s['even'],z['phase'],abs(z['bins'])*4.,
                           z['radius'][...,None]/24.,z['prob'][...,None]*6.),-1)
    odd = np.concatenate((s['odd'],z['bins']*6.,z['history'][...,None]*4.,
                          z['shift'][...,None]*5.,turn[...,None]*3.),-1)
    return dict(even=even,odd=odd,radius=z['radius'],prob=z['prob'],turn=turn,
                inertia=s['inertia'],nominal=nominal,delta=s['delta']+z['shift'],paths=s['paths'],
                geometry=s['geometry'],hit=z['hit'],early=z['early'],onset=z['onset'],bins=z['bins'],
                reference_inc=z['inc'],reference_peak=s['phase'][...,0])


def basis(net,s,state):
    h = s['nominal'].shape[1]
    decay = .75**np.arange(h)[None,:,None]
    memory = state['odd'][:,None]*decay
    shared = state['even'][:,None]*decay
    # Even contact probabilities modulate signed estimated spin. The prior
    # stroke features carry across a queue without injecting new measurements.
    turn = s['turn']
    mod = np.stack((s['hit'],s['early'],s['prob']*5.,s['radius']/25.,abs(turn)*2.),-1)
    coupling = (memory[...,:3,None]*mod[...,None,:]).reshape(*memory.shape[:2],-1)
    signed = np.clip(np.concatenate((s['odd'],memory,coupling),-1),-4.,4.)
    common = np.clip(np.concatenate((s['even'],shared,abs(memory)),axis=-1),-4.,4.)
    x,y = signed@net['signed'],common@net['shared']
    a,b = np.tanh(y+x),np.tanh(y-x)
    return dict(odd=np.concatenate((signed,.5*(a-b)),-1),
                even=np.concatenate((common,.5*(a+b)),-1))


def integral(profile):
    """Trapezoidal integral of linear interpolation of nine mN·m·s samples."""
    return .0000125*(profile[...,1:]+profile[...,:-1]).sum(-1)


def profile(net,s,x):
    raw = x['odd']
    curve = np.clip(raw@net['profile'],-4.,4.)
    angle = np.clip(integral(curve)/s['inertia'],-1.5,1.5)
    local = np.clip(angle-s['turn'],-1.,1.)
    # V106 impulse balance is preserved. Update the complement when target
    # spin changes, holding the estimated net external impulse fixed.
    target = np.diff(curve[...,[4,5,6,8]],axis=-1)*.001
    external = s['reference_inc'][...,2]
    inc = np.stack((target,external-target,external),-1)
    transfer = np.concatenate((curve,angle[...,None],local[...,None]),-1)
    reg = np.concatenate((raw,transfer,prior.lag(transfer),np.cumsum(transfer,axis=1)),-1)
    return dict(curve=curve,inc=inc,local=local,reg=reg)


def alternatives(net,s,d):
    direct = np.clip(d['reg']@net['direct'],-.65,.65)
    change = np.clip(d['reg']@net['change'],-.65,.65)
    carry = np.cumsum(change,axis=1)
    physical = np.cumsum(d['local'],axis=1)
    return np.stack((direct,carry,physical),axis=-1)


def predict(net,s,o,training=False):
    state = estimate(net,o)
    x = basis(net,s,state)
    z = profile(net,s,x)
    terms = alternatives(net,s,z)
    h = np.arange(terms.shape[1])
    shift = np.clip((terms*net['gain'][h]).sum(-1),-.75,.75)
    danger = np.stack((abs(s['turn'])*4.,s['prob']*8.,s['radius']/24.,abs(shift)*4.,
                       abs(z['local'])*4.,abs(terms[...,1])*4.,abs(z['curve'][...,4])),axis=-1)
    risk = np.concatenate((x['even'],danger,np.maximum.accumulate(danger,axis=1),
                           np.cumsum(danger,axis=1)*.5),axis=-1)
    out = dict(**z,terms=terms,shift=shift,risk=np.clip(risk,-5.,5.),observed=state['peak'])
    if training:
        return out
    scale = np.exp(np.clip(out['risk']@net['scale'],0.,4.))
    radius = np.minimum(180.,net['quantile'][h]*scale)
    score = out['risk']@net['classify']
    logit = net['temperature'][h]*score+net['offset'][h]
    return dict(**out,radius=radius,prob=sigmoid(logit))


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V106 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if (not all(np.isfinite(v).all() for v in net.values()) or net['gain'].shape!=(4,3)
            or net['quantile'].shape!=(4,) or net['offset'].shape!=(4,)):
        raise ValueError('Malformed V111 weights')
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
    s = signals(net['prior'],np.repeat(observed[None],n,0),pad(commands),pad(guides),props,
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
