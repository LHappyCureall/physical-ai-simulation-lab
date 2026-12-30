"""V148. Predict signed yaw errors from friction and the swept contact patch."""
from pathlib import Path

import numpy as np

from brake_lab import spin as prior
from brake_lab.spin import (PAST, TAIL, history_from, observe, pack, rotate, sigmoid,
                            wrap, yaw, detail)
from focus_lab.tail import logit
from object_lab.observations import digest
from pose_lab.geometry import CELL, PADDLE

DIR = Path(__file__).resolve().parents[1]/'reference/repeat/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 32
MEMBERS = 4


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def dot(a,b):
    return (a*b).sum(-1)


def signals(net,obs,commands,guide,props,tiles,count):
    s = prior.signals(prior.base(net['prior']),obs,commands,guide,props,tiles,count)
    s.update(obs=obs,commands=commands,tiles=tiles,count=count,props=props)
    return s


def patch(s,p):
    """Soft first-contact patch and anisotropy in push coordinates.

    An oriented square and the rectangular tool are projected along and across
    the ray. Weights favor tiles that overlap the tool and arrive first. These
    projections are features only. The collision verifier uses its own geometry.
    """
    u = s['commands']
    v = u[...,2:4]-u[...,:2]
    length = np.linalg.norm(v,axis=-1).clip(.001)
    axis = v/length[...,None]
    x = np.concatenate((s['obs'][:,None,0,:2],s['paths'][:,:-1,0,:2]),axis=1)
    angle = np.concatenate((s['initial139'],yaw(p['quaternion'][:,:-1])),1)
    c,t = np.cos(angle),np.sin(angle)
    centers = s['tiles'][:,None]@np.stack((c,t,-t,c),-1).reshape(*angle.shape,2,2)
    valid = np.arange(centers.shape[2])[None,None,:]<s['count'][:,None,None]
    a = dot(axis[...,None,:],centers)/CELL
    b = cross(axis[...,None,:],centers)/CELL
    margin = x-u[...,:2]
    y = cross(axis,margin)/CELL
    reach = (length-dot(axis,margin))/CELL
    theta = angle-np.arctan2(axis[...,1],axis[...,0])
    half = .5*(abs(np.cos(theta))+abs(np.sin(theta)))
    tool = .5*np.asarray(PADDLE[:2])/CELL
    available = half+abs(axis)@tool[::-1]
    across = y[...,None]+b
    overlap = available[...,None]-abs(across)
    depth = (reach+half+abs(axis)@tool)[...,None]-a
    # A smooth minimum avoids discontinuities at nearly simultaneous hits.
    w = valid*sigmoid(overlap*8.)*sigmoid(depth*8.)*np.exp((-6.*a).clip(-20.,20.))
    w /= w.sum(-1,keepdims=True).clip(.001)
    av = lambda z:(valid*z).sum(-1)/s['count'][:,None]
    local = lambda z:(w*z).sum(-1)
    displacement = (s['paths'][:,:,0,:2]-x)/CELL
    side = cross(axis,displacement)
    travel = dot(axis,displacement)
    soft = local(-b)
    # Contact point within the paddle width, measured from the object center.
    center = local(-b+np.clip(across,-half[...,None],half[...,None]))
    return [y,side,av(a*b),av(a*a*b),av(b*b*b),np.sin(4.*theta),
            soft,center,local(b*depth),soft*travel,center*travel], [
            reach,length/CELL,length/u[...,4].clip(.01),travel,abs(side),
            av(a*a),av(b*b),av(a*a*a),av(a*b*b),np.cos(4.*theta),
            local(overlap),local(depth),local(b*b)-soft**2,available,abs(axis[...,1])]


def features(s,o,p):
    odd,even = patch(s,p)
    heading = yaw(p['quaternion'])
    delta = wrap(np.diff(heading,axis=1,prepend=s['initial139']))
    guide = wrap(s['guide139']-heading)
    high,rev = p['high_prob'],p['reverse_prob']
    curve = (p['angular_peak']*p['angular_mass']).sum(-1)
    turns = wrap(heading-s['initial139'])
    odd.extend([delta,delta*rev,delta*high,turns,turns*high,guide,curve,
                s['strike'][...,4],s['strike'][...,5],p['recoil_deg']/20.])
    even.extend([high,rev,p['switch_prob'],p['prob']*5.,abs(delta),abs(turns),
                 p['radius']*.03,s['strike'][...,0],s['strike'][...,3],
                 s['early'],s['onset'],s['hit']])
    i = np.arange(len(heading))
    j = np.maximum(0,o['mask'].sum(1)-1)
    for target,k,indices in ((odd,'odd',(0,2,3,4)),(even,'even',(1,3,4,5,8,9))):
        for col in indices:
            target.append(np.broadcast_to((o[k][i,j,col]*o['mask'].any(1))[:,None],heading.shape))
    return np.stack([*odd,*even],axis=-1).clip(-6.,6.),len(odd)


def tensor(net,x):
    return np.clip((x-net['center'])/net['span'],-4.,4.)


def estimate(net,x):
    # Share the latent dynamics across reflections. Only the antisymmetric
    # output can modify yaw. Averaging the two probabilities removes handedness.
    sample = tensor(net,x)
    xx = np.concatenate((sample,sample*net['mirror']))
    state = np.zeros((len(net['input']),len(xx),WIDTH))
    out = []
    for k in range(x.shape[1]):
        state = np.tanh(xx[:,k]@net['input']+state@net['memory']+net['bias'])
        out.append(state@net['readout']+net['offset'])
    a,b = np.split(np.stack(out,2),2,axis=1)
    step,level = np.moveaxis(np.tanh((a[...,:2]-b[...,:2])*.5),-1,0)
    change = 20.*np.cumsum(step,axis=-1)+10.*level
    return change.mean(0),change.std(0),(.5*(a[...,2:]+b[...,2:])).mean(0)


def predict(net,s,o,parent=None):
    p = prior.predict(net['prior'],s,o) if parent is None else parent
    x,_ = features(s,o,p)
    change,std,aux = estimate(net,x)
    h = x.shape[1]
    gain = net['gain'][:h]
    delta = np.radians((change*gain).clip(-35.,35.))
    odds = logit(p['prob'])+net['offset_risk'][:h]+net['risk']*(aux[...,1]-logit(p['prob']))
    radius = np.hypot(p['radius'],gain*std)*net['width'][:h]
    return dict(p,parent=p,quaternion=rotate(p['quaternion'],delta),shift=p['shift']+delta,
                correction=delta,patch_deg=change,patch_std_deg=std,aux=aux,
                prob=sigmoid(odds),radius=np.minimum(180.,radius),
                reverse_prob=(1.-net['mix'])*p['reverse_prob']+net['mix']*sigmoid(aux[...,0]))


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
            raise ValueError('Changed V142 checkpoint')
        net = {k:z[k] for k in z.files if k!='parent'}
    m,w,d = MEMBERS,WIDTH,58
    shapes = dict(input=(m,d,w),memory=(m,w,w),readout=(m,w,4),bias=(m,1,w),offset=(m,1,4),
                  center=(d,),span=(d,),mirror=(d,),gain=(4,),risk=(),offset_risk=(4,),
                  mix=(),width=(4,))
    if (shapes.keys()!=net.keys() or any(net[k].shape!=v or not np.isfinite(net[k]).all()
           for k,v in shapes.items()) or any(net[k].min()<=0. for k in ('span','width'))
           or not np.array_equal(net['mirror'],np.r_[-np.ones(25),np.ones(33)])):
        raise ValueError('Malformed V148 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
