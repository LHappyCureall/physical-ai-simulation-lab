"""Portable object filters and graph recurrent inference. No simulator imports."""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from pose_lab.push import orient
from pose_lab.representation import ORIGIN, SCALE
from pose_lab.predict import recurrent
from unified_lab.model import FREE, TOOL, geometry, tool_features
from unified_lab.shapes import catalog, offsets

CENTER = np.array([.225, .32], 'f')
WIDTH = np.array([.105, .24], 'f')
TAU = [5, 10, 15, 24, 36, 60, 120]


def encode(s):
    if s.shape[-1]==7:
        s = np.concatenate((s,np.zeros((*s.shape[:-1],6),s.dtype)),-1)
    r = orient(s)[..., :2, :].reshape(*s.shape[:-1], 6)
    return np.concatenate(((s[..., :3]-ORIGIN)/SCALE, r, s[...,7:10], s[...,10:]/12), -1).astype('f')


def control(f):
    # Inputs are impulses in units of 0.2 Ns. Never divide by the hidden mass.
    return (f.reshape(len(f), -1, 12, *f.shape[2:]).sum(2)/24).astype('f')


def free_sensor(pre, f):
    dx = (pre[...,0][:,TAU]-pre[:,:1,:,0]).transpose(0,2,1)
    return np.concatenate(((f[...,0].sum(1)[...,None]/120-.067)/.012,
                          dx/[.005,.010,.016,.022,.026,.026,.026]),-1).astype('f')


def probe_features(s, cmd, g, shapes):
    return np.column_stack((g[:,0], encode(s)[:,0,3:9], tool_features(s,cmd,shapes))).astype('f')


def response(s, end, impulse):
    r = orient(end[:,0])@orient(s[:,0]).swapaxes(-2,-1)
    return np.column_stack(((end[:,0,:2]-s[:,0,:2])/[.06,.02],
                         np.arctan2(r[:,1,0],r[:,0,0]),impulse/.16)).astype('f')


def pack(src, key):
    with np.load(src/f'{key}.npz') as d:
        s, f, pre = d['state'][:,::12], d['force'], d['probe_state']
        ids = d['ids']
        tiles = [offsets(c) for c in catalog()]
        shapes = [tuple(tiles[i] for i in row) for row in ids]
        g = np.stack([geometry([a]) for a in tiles])[ids]
        w, t, n = s.shape[:3]
        a = np.zeros((w,n,27),'f')
        y = (d['props']-CENTER)/WIDTH
        hit = d['pair'].reshape(w,t-1,12,n,n).sum(2)>.001
        if key.startswith('arm'):
            a[:,0] = tool_features(s[:,0],d['cmd'],shapes)
            p = np.column_stack((probe_features(pre[:,0],d['probe_cmd'],g,shapes),
                                 response(pre[:,0],pre[:,-1],d['probe_push'].sum((1,2)))))
            s[...,:2] -= s[:,:1,:1,:2].copy()
        else:
            p = free_sensor(pre,d['probe_force'])
        return dict(x=encode(s), u=control(f), g=g, p=p, y=y, a=a, hit=hit, ids=ids)


def linear(x,w,name):
    return x@w[name+'.weight'].T+w[name+'.bias']


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-65.,65.)))


def mlp(x,w,name):
    z = linear(x,w,name+'.0')
    return linear(z*sigmoid(z),w,name+'.2')


def identify(p, w, n):
    if p.ndim==3:
        return mlp(p,w,'free_id')
    z = np.zeros((len(p),n,8),'f')
    z[:,0] = mlp(p,w,'arm_id')
    return z


def run(x, g, a, z, u, w, hand=False, graph=True, features=False):
    """Return normalized motion, log planar RMS and directed edge logits."""
    b,t,n = u.shape[:3]
    ctx = np.concatenate((x,g,a,z,np.full((b,n,1),hand,'f')),-1)
    h = recurrent(ctx.reshape(b*n,-1),u.transpose(0,2,1,3).reshape(b*n,t,3),
                  w,'rnn','head').reshape(b,n,t,-1).transpose(0,2,1,3)
    pos = x[:,None,:,:3]+h[...,:3]*((TOOL[:3] if hand else SCALE)/SCALE)
    rel = pos[:,:,None,:,:]-pos[:,:,:,None,:]
    e = (linear(h,w,'receiver')[:,:,:,None]+linear(h,w,'sender')[:,:,None]+
         linear(np.concatenate((rel,rel**2),-1),w,'relative'))
    e = linear(e*sigmoid(e),w,'edge')
    logits = e[...,0]
    mask = 1-np.eye(n,dtype='f')
    msg = ((sigmoid(logits)*mask)[...,None]*e[...,1:]).sum(-2)
    if not graph:
        msg.fill(0.)
    out = mlp(np.concatenate((h,msg),-1),w,'readout')
    result = out[...,:6]+h[...,:6],out[...,6].clip(-5,2),logits
    return (*result,out[...,7:]) if features else result


def predict(s,x,g,a,z,u,w,hand,graph=True):
    d,logs,logits = run(x,g,a,z,u,w,hand,graph)
    scale = TOOL if hand else FREE
    delta = d*scale
    xyz = s[:,None,:,:3]+delta[...,:3]
    rot = Rotation.from_rotvec(delta[...,3:].reshape(-1,3)).as_matrix().reshape(*d.shape[:-1],3,3)
    quat = Rotation.from_matrix((rot@orient(s)[:,None]).reshape(-1,3,3)).as_quat()
    pose = np.concatenate((xyz,quat.reshape(*d.shape[:-1],4)),-1)
    rms = np.exp(logs)*scale[0]*w.get('gain',np.ones(2))[int(hand)]
    prob = sigmoid(logits-np.float32(np.log(20.)))*(1-np.eye(s.shape[1],dtype='f'))
    return pose,rms,prob


def forecast(s,f,layout,models,z,graph=True):
    b,n = s.shape[:2]
    g = np.broadcast_to(geometry(layout).reshape(n,12),(b,n,12))
    return predict(s,encode(s),g,np.zeros((b,n,27),'f'),z,control(f),models,False,graph)


def push(s,cmd,layout,w,z,graph=True):
    b,n = s.shape[:2]
    g = np.broadcast_to(geometry(layout).reshape(n,12),(b,n,12))
    a = np.zeros((b,n,27),'f')
    a[:,0] = tool_features(s,cmd,[layout]*b)
    pos = s.copy()
    pos[...,:2] -= pos[:,:1,:2].copy()
    return predict(s,encode(pos),g,a,np.broadcast_to(z,(b,n,8)),
                   np.zeros((b,10,n,3),'f'),w,True,graph)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='Pack the training and validation worlds')
    cli.add_argument('src',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('keys',nargs='+')
    args = cli.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    for k in args.keys:
        out = pack(args.src,k)
        np.savez_compressed(args.dest/f'{k}.npz',**out)
        print(k,out['x'].shape,flush=True)
