"""V150. Recurrent three-sign angular momentum forecasts with rare-event replay."""
from pathlib import Path

import numpy as np

from repeat_lab import spin as prior
from repeat_lab.spin import PAST, TAIL, history_from, observe, pack, rotate, sigmoid, wrap, yaw
from brake_lab.spin import MIN_SPIN, reversed_spin
from object_lab.observations import digest
from pose_lab.geometry import CELL

DIR = Path(__file__).resolve().parents[1]/'reference/belief/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 48
OUTPUT = 13
FEATURES = 80


def signals(parent,*args):
    return prior.signals(parent['prior'],*args)


def features(s,o,p):
    """Express the paddle lever, travel and nearest peer in the moving push frame."""
    x,odd = prior.features(s,o,p['parent'])
    u = s['commands']
    start = np.concatenate((s['obs'][:,None,:,:2],s['paths'][:,:-1,:,:2]),axis=1)
    delta = s['paths'][...,:2]-start
    direction = u[...,2:4]-u[...,:2]
    length = np.linalg.norm(direction,axis=-1).clip(.001)
    axis = direction/length[...,None]
    margin = (start[:,:,0]-u[...,:2])/CELL
    offset = margin+delta[:,:,0]/CELL
    peers = start[:,:,1:]-start[:,:,:1]
    gap = np.linalg.norm(peers,axis=-1)
    nearest = np.take_along_axis(peers,gap.argmin(-1)[...,None,None],axis=-2)[:,:,0]/CELL
    peer_step = np.linalg.norm(delta[:,:,1:],axis=-1).max(-1)
    cosine,sine = axis[...,0],axis[...,1]
    leverage = prior.cross(axis,margin)
    travel = prior.dot(axis,delta[:,:,0])/CELL
    push = length/CELL
    home = prior.dot(axis,margin)
    prior_turn = wrap(np.diff(yaw(p['quaternion']),axis=1,prepend=s['initial139']))
    mu = np.broadcast_to(s['props'][:,None,0],home.shape)
    inertia = np.broadcast_to(s['inertia'],home.shape)
    peak = p['angular_peak']
    mass = p['angular_mass']
    cross = np.stack((leverage*travel,prior.cross(axis,offset),prior.cross(axis,nearest),
                      prior_turn,sine*cosine*(cosine**2-sine**2),p['patch_deg']/20.,
                      mass[...,2]-mass[...,0],(peak*mass).sum(-1)),axis=-1)
    gain = np.stack((abs(leverage),home,prior.dot(axis,offset)-push,prior.dot(axis,nearest),
                     abs(prior.cross(axis,nearest)),peer_step/CELL,mu,inertia*2000.,
                     mass[...,1],(abs(peak)*mass).sum(-1),p['patch_std_deg']/20.,
                     abs(prior_turn),p['prob']*5.,np.broadcast_to(np.arange(x.shape[1]),home.shape)),axis=-1)
    return np.concatenate((x[...,:odd],cross,x[...,odd:],gain),-1).clip(-6.,6.),odd+cross.shape[-1]


def latent(net,x):
    a = np.clip((x-net['center'])/net['span'],-4.,4.)
    seq = np.concatenate((a,a*net['mirror']))@net['input']+net['bias']
    state = np.zeros_like(seq[:,0])
    rows = []
    for k in range(x.shape[1]):
        state = np.tanh(seq[:,k]+state@net['memory'])
        rows.append(state@net['readout']+net['offset'])
    y,r = np.split(np.stack(rows,axis=1),2,axis=0)
    return .5*(y+r[...,net['indices']]*net['signs'])


def hypotheses(raw,inertia,temperature):
    # The active peaks have a required sign, and the center stays in the dead band.
    a,b,c = np.moveaxis(raw[...,3:6],-1,0)
    peak = np.stack((-MIN_SPIN-np.logaddexp(0.,a),MIN_SPIN*np.tanh(b),
                     MIN_SPIN+np.logaddexp(0.,c)),-1)
    logits = raw[...,:3]/temperature
    mass = np.exp(logits-logits.max(axis=-1,keepdims=True))
    mass /= mass.sum(axis=-1,keepdims=True)
    # The predicted effective duration incorporates frictional decay and opposing impulses.
    duration = .025+.095*sigmoid(raw[...,6:9])
    base = np.degrees(.001*duration*peak/inertia[...,None])
    turns = base.clip(-90.,90.)+18.*np.tanh(raw[...,9:12])
    step = (mass*turns).sum(-1)
    sigma = np.sqrt((mass*(turns-step[...,None])**2).sum(-1))
    return dict(angular_mass=mass,angular_peak=peak,angular_yaw_deg=turns,
                moment_spread_deg=sigma,step_deg=step,risk_logit=raw[...,12])


def correction(s,p,m):
    # Preserve already integrated increments. Attenuate distant changes when
    # hypothesis disagreement approaches the ten-degree design target.
    old = np.diff(yaw(p['quaternion']),axis=1,prepend=s['initial139'])
    residual = wrap(np.radians(m['step_deg'])-old)
    trust = np.maximum(0.,1.-m['moment_spread_deg']/10.)**np.arange(old.shape[1])
    return np.cumsum(trust*residual,axis=1)


def predict(net,s,o,parent=None):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    x,_ = features(s,o,p)
    raw = latent(net,x)
    m = hypotheses(raw,s['inertia'],net['temperature'])
    time = slice(0,x.shape[1])
    update = correction(s,p,m)
    delta = (net['gain']*update).clip(-np.pi/2,np.pi/2)
    odds = prior.logit(p['prob'])
    risk = sigmoid(odds+net['risk']*(m['risk_logit']-odds)+net['adjust'][time])
    radius = np.minimum(180.,np.hypot(p['radius'],.5*m['moment_spread_deg'])*net['width'][time])
    return dict(p,**m,parent=p,quaternion=rotate(p['quaternion'],delta),shift=p['shift']+delta,
                correction=delta,prob=risk,radius=radius)


def detail(z,i):
    row = prior.detail(z,i)
    peak = z['angular_peak'][i,0]
    mass = z['angular_mass'][i,0]
    center = float(mass@peak)
    return dict(row,momentum_mean=center,momentum_sd=float(np.sqrt(mass@(peak-center)**2)),
                moment_spread_deg=float(z['moment_spread_deg'][i,0]))


def forecast(net,observed,commands,guides,mu,mass,impulse,layout,history=None,*,details=None,nospin=False):
    if nospin:
        return prior.forecast(net['prior'],observed,commands,guides,mu,mass,impulse,layout,
                              history=history,details=details)
    if len(commands)!=len(guides) or any(len(u)!=len(g) or not 1<=len(u)<=4
                                         for u,g in zip(commands,guides)):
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
    s = signals(net['prior'],np.repeat(observed[None],n,0),pad(commands),pad(guides),props,
                tiles,np.full(n,tiles.shape[1]))
    history = observe(*pack(history,observed),props[:1])
    o = {k:np.broadcast_to(v,(n,*v.shape[1:])) for k,v in history.items()}
    z = predict(net,s,o)
    if details is not None:
        details.extend(detail(z,i) for i in range(n))
    paths = s['paths']
    paths[:,:,0,3:] = z['quaternion']
    return [(paths[i,:k],s['delta'][i,:k]+z['shift'][i,:k],z['radius'][i,:k],z['prob'][i,:k])
            for i,k in enumerate(map(len,commands))]


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('Changed V148 checkpoint')
        net = {k:z[k] for k in z.files if k!='parent'}
    d,w,m = FEATURES,WIDTH,OUTPUT
    shapes = dict(input=(d,w),memory=(w,w),readout=(w,m),bias=(w,),offset=(m,),
                  center=(d,),span=(d,),mirror=(d,),gain=(),risk=(),adjust=(4,),
                  width=(4,),temperature=(),indices=(m,),signs=(m,))
    if (shapes.keys()!=net.keys() or any(net[k].shape!=v or not np.isfinite(net[k]).all()
           for k,v in shapes.items()) or any(net[k].min()<=0. for k in ('span','width','temperature'))
           or not np.array_equal(net['indices'],[2,1,0,5,4,3,8,7,6,11,10,9,12])
           or not np.array_equal(net['mirror'],np.r_[-np.ones(33),np.ones(47)])):
        raise ValueError('Malformed V150 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
