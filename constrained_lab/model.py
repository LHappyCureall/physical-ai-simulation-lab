"""Three SE(3) hypotheses from a common recurrent graph, followed by a batched contact solve."""
import numpy as np
from scipy.spatial.transform import Rotation

from object_lab.model import (run as base_run, FREE, TOOL, CENTER, WIDTH, control, encode, geometry,
                              orient, tool_features, sigmoid)
from .contact import solve


def tiles(layout):
    return np.stack([np.pad(a,((0,7-len(a)),(0,0)),mode='edge') for a in layout]).astype('f')


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def components(x,g,a,z,u,w,hand=False,graph=True,endpoint=False):
    y,log,logits,extra = base_run(x,g,a,z,u,w,hand,graph,features=True)
    if endpoint:
        y,log,logits,extra = [q[:,-1:] for q in (y,log,logits,extra)]
    d = np.stack((y,y+extra[...,0:6],y+extra[...,6:12]),axis=2)
    return d,log,logits,.5+sigmoid(extra[...,12])


def decode(initial,layout,z,outputs,w,hand,constrain=True,**opts):
    d,log,logit,k = outputs
    scale = TOOL if hand else FREE
    delta = d*scale
    raw = initial[:,None,None,:,:3]+delta[...,:3]
    r = Rotation.from_rotvec(delta[...,3:].reshape(-1,3)).as_matrix().reshape(*raw.shape[:-1],3,3)
    rot = r@orient(initial)[:,None,None]
    mass = CENTER[0]+WIDTH[0]*np.clip(z[...,0],-1,1)
    args = (raw,rot,tiles(layout),mass[:,None,None],np.ones_like(mass)[:,None,None],k[:,:,None])
    stats = {}
    if constrain:
        result = solve(*args,arena=not hand,**opts)
        if opts.get('stats'):
            xyz,stats = result
        else:
            xyz = result
    else:
        xyz = raw
    q = Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat().reshape(*raw.shape[:-1],4)
    poses = np.concatenate((xyz,q),-1)
    rms = np.exp(log)*scale[0]*w.get('gain',np.ones(2))[int(hand)]
    prob = sigmoid(logit-np.float32(np.log(20.)))*(1.-np.eye(len(layout),dtype='f'))
    return poses[:,:,0],dict(hypotheses=poses,rms=rms,prob=prob,stats=stats,raw=raw,k=k)


def forecast(s,f,layout,w,z,graph=True,constrain=True,**opts):
    b,n = s.shape[:2]
    g = np.broadcast_to(geometry(layout).reshape(n,12),(b,n,12))
    outputs = components(encode(s),g,np.zeros((b,n,27),'f'),z,control(f),w,False,graph)
    return decode(s,layout,z,outputs,w,False,constrain,**opts)


def push(s,cmd,layout,w,z,constrain=True,endpoint=True,**opts):
    b,n = s.shape[:2]
    g = np.broadcast_to(geometry(layout).reshape(n,12),(b,n,12))
    z = np.broadcast_to(z,(b,n,8))
    a = np.zeros((b,n,27),'f')
    a[:,0] = tool_features(s,cmd,[layout]*b)
    pos = s.copy()
    pos[...,:2] -= pos[:,:1,:2].copy()
    outputs = components(encode(pos),g,a,z,np.zeros((b,10,n,3),'f'),w,True,True,endpoint)
    return decode(s,layout,z,outputs,w,True,constrain,**opts)
