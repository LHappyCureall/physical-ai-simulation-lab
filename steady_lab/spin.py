"""V155. Angular reversal and long-range residuals from a swept paddle contact."""
from pathlib import Path
import numpy as np

from belief_lab import spin as prior
from belief_lab.spin import (PAST, TAIL, MIN_SPIN, history_from, observe, pack,
                             rotate, sigmoid, wrap, yaw, reversed_spin)
from focus_lab.tail import logit
from object_lab.observations import digest
from pose_lab.geometry import CELL,PADDLE

DIR = Path(__file__).resolve().parents[1]/'reference/steady/world'
PARENT = prior.DIR/'weights.npz'
MEMBERS = 3
WIDTH = 40
OUTPUT = 6
FEATURES = 106
ODD = 44


def signals(net,*args):
    return prior.signals(net['prior'],*args)


def slab(s,p):
    """Entry and exit of an oriented tile against the translating paddle on four axes.

    The bodies stay fixed during this virtual sweep. Secondary contacts can
    change the actual lever, so use it as a feature rather than a constraint.
    """
    command = s['commands']
    start = np.concatenate((s['obs'][:,None,0,:2],s['paths'][:,:-1,0,:2]),axis=1)
    angle = np.concatenate((s['initial139'],yaw(p['quaternion'][:,:-1])),axis=1)
    c,t = np.cos(angle),np.sin(angle)
    tile_axes = np.stack((c,t,-t,c),-1).reshape(*angle.shape,2,2)
    axes = np.concatenate((np.broadcast_to(np.eye(2),tile_axes.shape),tile_axes),axis=2)
    centers = (s['tiles'][:,None]/CELL)@tile_axes
    valid = np.arange(centers.shape[2])<s['count'][:,None,None]
    half = np.asarray(PADDLE[:2])/(2.*CELL)
    travel = (command[...,2:4]-command[...,:2])/CELL
    origin = (start-command[...,:2])/CELL
    project = axes.swapaxes(-2,-1)
    distance = (origin[:,:,None]+centers)@project
    velocity = np.sum(axes*travel[:,:,None],axis=-1)[:,:,None,:]
    extent = (np.abs(axes)@half+.5*np.abs(tile_axes@project).sum(-2))[:,:,None,:]
    speed = np.abs(velocity)
    base = np.where(velocity<0.,-distance,distance)
    entry = (base-extent)/speed.clip(1.e-6)
    leave = (base+extent)/speed.clip(1.e-6)
    k = entry.argmax(-1)
    first = entry.max(-1)
    end = np.minimum(1.,leave.min(-1))
    hit = valid & (end>=np.maximum(first,0.))
    normals = np.take_along_axis(axes,k[...,None],axis=2)
    normals *= np.where((normals*travel[:,:,None]).sum(-1,keepdims=True)<0.,-1.,1.)
    # A closest point on the struck tile provides a torque proxy about the body center.
    local = -origin[:,:,None]+travel[:,:,None]*first.clip(0,1)[...,None]-centers
    point = centers+(local@tile_axes.swapaxes(-1,-2)).clip(-.5,.5)@tile_axes
    torque = prior.prior.cross(point,normals)
    length = np.linalg.norm(travel,axis=-1).clip(.05)
    axis = travel/length[...,None]
    arm = prior.prior.cross(point,axis[:,:,None])
    tangent = prior.prior.cross(axis[:,:,None],normals)
    soon = np.min(np.where(hit,first.clip(0,1),1.),axis=-1)
    separation = length[...,None]*(first.clip(0,1)-soon[...,None])
    weight = hit*np.exp(-8.*separation.clip(0.,5.))
    weight /= weight.sum(-1,keepdims=True).clip(.001)
    def mean(q):
        return (q*weight).sum(-1)
    moment = mean(torque)
    remaining = length*(1.-soon)
    drive = moment*remaining
    spread = np.maximum(0.,mean(torque**2)-moment**2)
    return [moment,mean(arm),mean(tangent),drive,mean(torque*abs(torque))],[
        abs(moment),spread,soon,remaining,hit.sum(-1),mean(abs(tangent)),abs(drive)]


def features(s,o,p):
    x,n = prior.features(s,o,p['parent'])
    signed,even = slab(s,p)
    expected = (p['angular_mass']*p['angular_peak']).sum(-1)
    step = wrap(np.diff(yaw(p['quaternion']),axis=1,prepend=s['initial139']))
    spread = p['moment_spread_deg']/25.
    difference = np.radians(p['step_deg'])-step
    rev = p['reverse_prob']
    signed.extend((expected,step*rev,difference,p['correction'],step*spread,
                   np.cumsum(step,axis=1)))
    even.extend((spread,abs(expected),abs(difference),p['prob'],p['angular_mass'][...,1],
                 np.cumsum(abs(step),axis=1),p['switch_prob'],p['high_prob']*rev))
    return np.concatenate((x[...,:n],np.stack(signed,-1),x[...,n:],np.stack(even,-1)),-1).clip(-6.,6.)


def latent(net,x):
    z = ((x-net['center'])/net['span']).clip(-4.,4.)
    a = np.concatenate((z,z*net['mirror']),axis=0)[None]@net['input'][:,None]+net['bias']
    state = np.zeros_like(a[:,:,0])
    rows = []
    for k in range(a.shape[2]):
        state = np.tanh(a[:,:,k]+state@net['memory'])
        rows.append(state@net['readout']+net['offset'])
    heads = np.stack(rows,2)
    # The first network is the fixed signed expert. Pool only event logits.
    pooled = np.concatenate((heads[0,...,:3],heads[...,3:].mean(0)),axis=-1)
    output,reflected = np.split(pooled,2,axis=0)
    return .5*(output+reflected*np.array([-1.,-1.,-1.,1.,1.,1.]))


def heads(raw):
    reverse = sigmoid(raw[...,3])
    recoil = np.tanh(raw[...,2])*20.
    proposal = 15.*np.tanh(raw[...,0])+np.cumsum(10.*np.tanh(raw[...,1])+reverse*recoil,axis=1)
    return proposal.clip(-60.,60.),recoil


def probabilities(net,p,raw):
    anchor = np.stack((p['reverse_prob'],p['prob'],p['switch_prob']),-1)
    offset = net['offsets'][:raw.shape[1]]
    odds = logit(anchor)
    scores = sigmoid(odds+net['mix']*(raw[...,3:]-odds)+offset)
    scores[:,0,2] = 0.
    return np.moveaxis(scores,-1,0)


def predict(net,s,o,parent=None):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    raw = latent(net,features(s,o,p))
    proposal,recoil = heads(raw)
    reverse,tail,switch = probabilities(net,p,raw)
    k = slice(0,raw.shape[1])
    delta = np.radians(proposal*net['gain'])
    radius = np.minimum(180.,p['radius']*net['width'][k])
    return dict(p,parent=p,quaternion=rotate(p['quaternion'],delta),shift=p['shift']+delta,
                correction=delta,prob=tail,radius=radius,reverse_prob=reverse,switch_prob=switch,
                recoil_deg=reverse*recoil,proposal_deg=proposal)


def detail(z,i):
    return dict(prior.detail(z,i),switch_prob=float(z['switch_prob'][i,0]),
                angular_update_deg=float(np.degrees(z['correction'][i,0])))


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
            raise ValueError('Changed V150 checkpoint')
        net = {k:z[k] for k in z.files if k!='parent'}
    d,w,m = FEATURES,WIDTH,OUTPUT
    shapes = dict(input=(MEMBERS,d,w),memory=(MEMBERS,w,w),readout=(MEMBERS,w,m),
                  bias=(MEMBERS,1,1,w),offset=(MEMBERS,1,m),
                  center=(d,),span=(d,),mirror=(d,),gain=(),mix=(3,),offsets=(4,3),width=(4,))
    if (shapes.keys()!=net.keys() or any(net[k].shape!=v or not np.isfinite(net[k]).all()
           for k,v in shapes.items()) or any(net[k].min()<=0. for k in ('span','width'))
           or not (0<=net['gain']<=1. and 0<=net['mix'].min()<=net['mix'].max()<=1.)
           or not np.array_equal(net['mirror'],np.where(np.arange(d)<ODD,-1.,1.))):
        raise ValueError('Malformed V155 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
