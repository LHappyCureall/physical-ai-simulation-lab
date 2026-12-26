"""V98. Predict continuous post-impact momentum and propagate its yaw correction."""
from pathlib import Path

import numpy as np
import torch

from lateral_lab import spin as prior
from lateral_lab.spin import dot,yaw,wrap,TAIL,ALPHA
from object_lab.observations import digest
from pose_lab.geometry import CELL


DIR = Path(__file__).resolve().parents[1]/'reference/tandem/world'
PARENT = prior.DIR/'weights.npz'
DT = np.array([.025,.025,.050])


def integrate(peak,raw):
    """Project the three phase impulses before integrating a continuous linear spin profile."""
    defect = raw[...,0]+raw[...,1]-raw[...,2]
    change = raw-defect[...,None]*np.array([1.,1.,-1.])/3.
    tail = peak[...,None]+np.cumsum(change[...,0],axis=-1)
    left = np.concatenate((peak[...,None],tail[...,:-1]),-1)
    return change,tail,((left+tail)*(.5*DT)).sum(-1)


def cues(obs,u,props,tiles,count,paths):
    """Approximate proximity, relative velocity and angular exchange at the predicted stroke."""
    start = np.concatenate((obs[:,None],paths[:,:-1]),1)
    dt = np.maximum(u[...,4],.1)
    velocity = (paths[...,:2]-start[...,:2])/dt[...,None,None]
    relative = velocity[:,:,1:]-velocity[:,:,:1]
    radius = paths[:,:,1:,:2]-paths[:,:,:1,:2]
    dist = np.linalg.norm(radius,axis=-1)
    proximity = 1./(1.+np.exp(np.clip(90.*(dist-.084),-25.,25.)))
    orbit = radius[...,0]*relative[...,1]-radius[...,1]*relative[...,0]
    approach = -dot(relative,radius)/np.maximum(dist,.005)
    # Score the likelihood of a neighbor-directed command using geometry only.
    distance = np.linalg.norm(start[...,:2]-u[:,:,None,:2],axis=-1)
    near = 1./(1.+np.exp(np.clip(90.*(distance[...,1:].min(-1)-distance[...,0]),-25.,25.)))
    scale = (dot(tiles,tiles)*(np.arange(tiles.shape[1])<count[:,None])).sum(-1)/count
    mass = np.maximum(props[:,1:2],.04)
    inertia = (scale[:,None]+CELL**2/6)*mass
    exchange = (proximity*orbit).sum(-1)*mass*1000.
    speed = (proximity*approach).sum(-1)*10.
    return inertia,exchange,speed,near


@torch.no_grad()
def signals(parent,obs,u,guide,props,tiles,count):
    args = obs,u,guide,props,tiles,count
    out,detail = parent['prior'](*(torch.as_tensor(x,dtype=torch.double) for x in args),details=True)
    base,inc = out.numpy(),detail['inc'].numpy()
    paths = np.array(guide,dtype=float,copy=True)
    paths[:,:,0,:2] += base[:,:,:2]
    paths[:,:,0,3:] = base[:,:,2:6]
    odd,even = prior.features(*args,paths,base[:,:,6])
    shift,risk = prior.basis(parent,odd,even)
    h = np.arange(u.shape[1])
    da,radius,p = prior.update(parent,shift,risk,h)
    angle = yaw(paths[:,:,0])+da
    half = angle*.5
    paths[:,:,0,5],paths[:,:,0,6] = np.sin(half),np.cos(half)
    inertia,exchange,speed,near = cues(obs,u,props,tiles,count,paths)
    peak = base[...,9]
    _,tail,area = integrate(peak,inc)
    phase = np.concatenate((peak[...,None],inc.reshape(*peak.shape,9)),axis=-1)*1000.
    extra = np.stack((exchange,np.cumsum(exchange,axis=1),area/inertia),-1)
    x = np.clip(np.concatenate((odd,phase,extra,odd*near[...,None]),-1),-4.,4.)
    lag = np.concatenate((np.zeros_like(x[:,:1]),x[:,:-1]),1)
    crossed = np.maximum.accumulate(near,axis=1)
    context = np.stack((speed,near,crossed,p*10.,radius/30.,crossed*h,
                        np.cumsum(abs(exchange),axis=1),np.cumsum(abs(speed),axis=1)),-1)
    shared = np.clip(np.concatenate((risk,context,abs(x)),axis=-1),-5.,5.)
    return dict(phase=phase,x=np.concatenate((x,lag),-1),shared=shared,paths=paths,
                nominal=angle,delta=base[...,6]+da,area=area,inertia=inertia,
                radius=radius,prob=p)


def transfer(net,s):
    delta = np.clip(s['x']@net['impulse'],-2.,2.)
    q = (s['phase']+delta)*.001
    inc,tail,area = integrate(q[...,0],q[...,1:].reshape(*q.shape[:2],3,3))
    turn = np.clip((area-s['area'])/s['inertia'],-1.,1.)
    # Each stroke starts a fresh peak. Carry the integrated heading discrepancy
    # through the next contact, without carrying spurious velocity through a stop.
    memory = np.cumsum(turn,axis=1)
    extra = np.stack((turn,memory,area/s['inertia'],tail[...,2]*1000.),-1)
    x = np.concatenate((s['x'],np.clip(extra,-4.,4.)),axis=-1)
    risk = np.concatenate((s['shared'],abs(x[...,-4:]),abs(delta)),axis=-1)
    return dict(x=x,risk=risk,turn=turn,memory=memory,inc=inc,tail=tail,peak=q[...,0])


def correction(net,z):
    return np.clip(z['x']@net['yaw']+net['carry']*z['memory'],-.3,.3)


def predict(net,s):
    z = transfer(net,s)
    shift = correction(net,z)
    h = np.arange(shift.shape[1])
    scale = np.exp(np.clip(z['risk']@net['scale'],0.,4.))
    radius = np.minimum(180.,net['quantile'][h]*scale)
    logits = z['risk']@net['classify']+net['offset'][h]
    prob = 1./(1.+np.exp(-np.clip(logits,-20.,20.)))
    return shift,radius,prob


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V95 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if not all(np.isfinite(x).all() for x in net.values()) or net['quantile'].shape!=(4,):
        raise ValueError('Malformed V98 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net


def forecast(net,observed,commands,guides,mu,mass,impulse,layout):
    """Predict (path, yaw correction, 90% angular radius, risk above 30 degrees)."""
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
    da,radius,probability = predict(net,s)
    half = .5*(s['nominal']+da)
    paths = s['paths']
    paths[:,:,0,5],paths[:,:,0,6] = np.sin(half),np.cos(half)
    return [(paths[i,:k],s['delta'][i,:k]+da[i,:k],radius[i,:k],probability[i,:k])
            for i,k in enumerate(map(len,commands))]


def batch(net,*args):
    return [(p,d) for p,d,_,_ in forecast(net,*args)]


def apply(net,observed,commands,guide,mu,mass,impulse,layout):
    return batch(net,observed,[commands],[guide],mu,mass,impulse,layout)[0]
