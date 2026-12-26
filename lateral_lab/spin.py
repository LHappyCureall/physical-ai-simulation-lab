"""V95. Tail-sensitive yaw residual and calibrated angular uncertainty above V90."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from relay_lab import world as prior


DIR = Path(__file__).resolve().parents[1]/'reference/lateral/world'
PARENT = prior.DIR/'weights.npz'
TAIL = 30.
ALPHA = .1


def yaw(x):
    a,b,c,d = np.moveaxis(x[...,-4:],-1,0)
    return np.arctan2(2*(a*b+c*d),1-2*(b*b+c*c))


def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


def dot(x,y):
    return (x*y).sum(-1)


def features(obs,u,guide,props,tiles,count,pred,delta):
    """Even features score risk. Odd features carry signed yaw information."""
    step = u[...,2:4]-u[...,:2]
    length = np.maximum(1.e-6,np.linalg.norm(step,axis=-1))
    along = step/length[...,None]
    left = np.stack((-along[...,1],along[...,0]),axis=-1)
    prev = np.concatenate((obs[:,None],pred[:,:-1]),1)
    lever = u[...,:2]-prev[:,:,0,:2]
    travel = pred[...,:2]-prev[...,:2]
    rotation = wrap(yaw(pred)-yaw(prev))
    turn = rotation[:,:,0]
    cumulative = wrap(yaw(pred[:,:,0])-yaw(obs[:,None,0]))
    increment = np.diff(delta,axis=1,prepend=np.zeros_like(delta[:,:1]))
    displacement = pred[:,:,0,:2]-guide[:,:,0,:2]
    gap = pred[:,:,1:,:2]-pred[:,:,:1,:2]
    separation = np.linalg.norm(gap,axis=-1)
    weight = 1./(1.+np.exp(90*(np.minimum(separation,.3)-.081)))
    neighbor = np.linalg.norm(travel[:,:,1:],axis=-1)
    mu,mass,impulse = np.broadcast_to(props[:,None],u.shape[:2]+(3,)).transpose(2,0,1)
    # Second central moment of tiles projected onto the proposed stroke.
    valid = np.arange(tiles.shape[1])<count[:,None]
    axis = np.arctan2(along[...,1],along[...,0])-yaw(prev[:,:,0])
    x,y = np.moveaxis(tiles,2,0)
    a = np.cos(axis)[...,None]*x[:,None]+np.sin(axis)[...,None]*y[:,None]
    b = -np.sin(axis)[...,None]*x[:,None]+np.cos(axis)[...,None]*y[:,None]
    def moment(x):
        return (x*valid[:,None]).sum(-1)*1000./count[:,None]
    spin = np.cumsum(abs(turn),axis=1)
    side = dot(lever,left)
    odd = np.stack((turn*2.,cumulative*2.,delta*5.,increment*6.,side*30.,
                    dot(travel[:,:,0],left)*35.,dot(displacement,left)*130.,
                    (rotation[:,:,1:]*weight).sum(-1)*4.,
                    (dot(gap,left[:,:,None])*weight).sum(-1)*16.,
                    moment(a*b)*2.,np.cumsum(side,axis=1)*15.),axis=-1)
    even = np.stack((length*10.,dot(lever,along)*14.,dot(travel[:,:,0],along)*14.,
                     dot(displacement,along)*100.,neighbor.sum(-1)*45.,
                     (separation.min(-1)-.09)*45.,weight.sum(-1),
                     (mu-.3)*6.,(mass-.2)*10.,impulse*4.,moment(a*a),moment(b*b),
                     length/np.maximum(u[...,4],.1)*4.,spin,
                     np.cumsum(weight.sum(-1),axis=1)*.5,
                     np.broadcast_to(np.arange(u.shape[1]),length.shape)*.5),axis=-1)
    return np.clip(odd,-3.,3.),np.clip(even,-3.,3.)


def basis(net,odd,even):
    # A shared nonlinear map evaluates each stroke and its lateral reflection.
    u = odd@net['signed']
    v = np.concatenate((even,abs(odd)),axis=-1)@net['shared']+net['bias']
    a,b = np.tanh(v+u),np.tanh(v-u)
    shift = np.concatenate((odd,(a-b)*.5),axis=-1)
    risk = np.concatenate((np.ones_like(even[...,:1]),even,abs(odd),(a+b)*.5),axis=-1)
    return shift,risk


def update(net,shift,risk,horizon):
    degrees = np.clip(shift@net['regression'],-20.,20.)*net['gain']
    sigma = np.exp(np.clip(risk@net['log_scale'],0.,4.))
    radius = np.minimum(180.,sigma*net['quantile'][np.minimum(horizon,3)])
    probability = 1./(1.+np.exp(-np.clip(risk@net['classifier'],-20.,20.)))
    return np.radians(degrees),radius,probability


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if str(z['parent'])!=digest(PARENT):
            raise ValueError('V90 checkpoint changed')
        net = {k:z[k] for k in z.files if k!='parent'}
    if not all(np.isfinite(x).all() for x in net.values()) or net['quantile'].shape!=(4,):
        raise ValueError('Malformed V95 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net


def forecast(net,observed,commands,guides,mu,mass,impulse,layout):
    """Return path, yaw change from guide in radians, 90% radius in degrees and tail risk."""
    if len(commands)!=len(guides) or any(len(c)!=len(g) or not len(c) for c,g in zip(commands,guides)):
        raise ValueError('Incompatible command and path lengths')
    if not len(commands):
        return []
    n,h = len(commands),max(map(len,commands))
    def pad(rows):
        return np.stack([np.asarray(r)[np.minimum(np.arange(h),len(r)-1)] for r in rows])
    raw = prior.batch(net['prior'],observed,commands,guides,mu,mass,impulse,layout)
    x = np.broadcast_to(observed,(n,3,7))
    props = np.tile([mu,mass,impulse],(n,1))
    tiles = np.repeat(np.asarray(layout[0])[None],n,0)
    paths,delta = zip(*raw)
    signals = features(x,pad(commands),pad(guides),props,tiles,np.full(n,tiles.shape[1]),
                       pad(paths),pad(delta))
    da,radius,probability = update(net,*basis(net,*signals),np.arange(h))
    out = []
    for j,(path,angle) in enumerate(raw):
        k = len(path)
        shift = da[j,:k]
        half = .5*(yaw(path[:,0])+shift)
        path[:,0,5] = np.sin(half)
        path[:,0,6] = np.cos(half)
        out.append((path,angle+shift,radius[j,:k],probability[j,:k]))
    return out


def batch(net,observed,commands,guides,mu,mass,impulse,layout):
    return [(p,d) for p,d,_,_ in forecast(net,observed,commands,guides,mu,mass,impulse,layout)]


def apply(net,observed,commands,guide,mu,mass,impulse,layout):
    return batch(net,observed,[commands],[guide],mu,mass,impulse,layout)[0]
