"""Portable V21 graph GRU, learned incoming twists and a final 25 ms contact interval."""
import numpy as np
from scipy.spatial.transform import Rotation
from pose_lab.geometry import FLOOR, HEIGHT, CELL
from pose_lab.physx import HALF
from object_lab.model import (FREE, TOOL, CENTER, WIDTH, control, encode, geometry, orient,
                              tool_features, sigmoid, run)
from constrained_lab.model import load, tiles

DT = 3./120.
SPEED = np.array([.55,.55,.65,6.,6.,9.],'f')


def expmap(v):
    if isinstance(v,np.ndarray):
        return Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)
    from constrained_lab.train import rotation
    return rotation(v)


def feasible(p,r,cells,arena):
    if isinstance(p,np.ndarray):
        lo = lambda x:x.min(-2)
        hi = lambda x:x.max(-2)
        cat = lambda x,y:np.concatenate((x,y),-1)
        xp = np
    else:
        import torch as xp
        lo = lambda x:x.amin(-2)
        hi = lambda x:x.amax(-2)
        cat = lambda x,y:xp.cat((x,y),-1)
    c = cells[...,0:1]*r[...,None,:,0]+cells[...,1:]*r[...,None,:,1]
    radius = (CELL*.5)*abs(r).sum(-1)+((HEIGHT-CELL)*.5)*abs(r[...,2])
    bottom = radius-lo(c)
    xy = p[...,:2]
    if arena:
        xy = xp.maximum(bottom[...,:2]-HALF,xp.minimum(xy,HALF-radius[...,:2]-hi(c)[...,:2]))
    return cat(xy,xp.maximum(p[...,2:],FLOOR+bottom[...,2:]))


def advance(p,r,twist,cells,count,mass,mu,*,arena=True,impulse=True,stats=False,**opts):
    """Incoming state to endpoint. The same operations are used by PyTorch and NumPy."""
    from .contact import solve
    p0 = feasible(p,r,cells,arena)
    v = twist[...,:3]
    if isinstance(p,np.ndarray):
        gravity = np.array([0.,0.,-9.81*DT],dtype=p.dtype)
    else:
        import torch
        zero = v[...,0]*0.
        gravity = torch.stack((zero,zero,zero-9.81*DT),-1)
    v = v+gravity
    omega = twist[...,3:]
    diagnostics = {}
    if impulse:
        result = solve(p0,r,v,omega,cells,count,mass,mu,dt=DT,stats=stats,table_mu=.32,**opts)
        v,omega = result[:2]
        if stats:
            diagnostics = result[2]
    R = expmap(omega*DT)@r
    P = feasible(p0+v*DT,R,cells,arena)
    return P,R,v,omega,diagnostics


def decode(s,layout,z,x,g,a,u,w,hand,*,endpoint=False,branches=False,graph=True,**opts):
    y,log,edge,h = run(x,g,a,z,u,w,hand,graph,features=True)
    if endpoint:
        y,log,edge,h = (q[:,-1:] for q in (y,log,edge,h))
    d = np.stack((y,y+h[...,:6],y+h[...,6:12]),axis=2) if branches else y[:,:,None]
    scale = TOOL if hand else FREE
    d = d*scale
    p = s[:,None,None,:,:3].astype(float)+d[...,:3]
    r = expmap(d[...,3:])@orient(s)[:,None,None]
    velocity = np.tanh(h[...,13:19])*SPEED
    twist = np.broadcast_to(velocity[:,:,None],(*p.shape[:-1],6)).astype(float)
    mass,mu = np.moveaxis(CENTER+WIDTH*np.clip(z[...,:2],-1,1),-1,0)
    cells = tiles(layout).astype(float)
    count = np.array([len(o) for o in layout],dtype=float)
    q,rot,v,omega,stat = advance(p,r,twist,cells,count,mass[:,None,None],mu[:,None,None],
                                  arena=not hand,**opts)
    quat = Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat().reshape(*q.shape[:-1],4)
    poses = np.concatenate((q,quat),-1)
    rms = np.exp(log)*scale[0]*w.get('gain',np.ones(2))[int(hand)]
    prob = sigmoid(edge-np.float32(np.log(20.)))*(1.-np.eye(len(layout),dtype='f'))
    return poses[:,:,0],dict(hypotheses=poses,rms=rms,prob=prob,velocity=v[:,:,0],
                             omega=omega[:,:,0],incoming=velocity,stats=stat)


def forecast(s,f,layout,w,z,**opts):
    b,n = s.shape[:2]
    g = np.broadcast_to(geometry(layout).reshape(n,12),(b,n,12))
    return decode(s,layout,z,encode(s),g,np.zeros((b,n,27),'f'),control(f),w,False,**opts)


def push(s,cmd,layout,w,z,endpoint=True,branches=True,**opts):
    b,n = s.shape[:2]
    g = np.broadcast_to(geometry(layout).reshape(n,12),(b,n,12))
    z = np.broadcast_to(z,(b,n,8))
    a = np.zeros((b,n,27),'f')
    a[:,0] = tool_features(s,cmd,[layout]*b)
    pos = s.copy()
    pos[...,:2] -= pos[:,:1,:2].copy()
    return decode(s,layout,z,encode(pos),g,a,np.zeros((b,10,n,3),'f'),w,True,
                  endpoint=endpoint,branches=branches,**opts)
