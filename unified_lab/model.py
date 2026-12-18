"""One shape-conditioned recurrent SE(3) model for contact and external forces."""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.push import orient, load
from pose_lab.predict import recurrent
from pose_lab.representation import inputs, STRIDE
from pose_lab.geometry import CELL
from .protocol import tabletop, sample, forces, layouts

FREE = np.array([.22,.22,.10,1.,1.,1.], 'f')
TOOL = np.array([.050,.035,.012,.35,.35,.65], 'f')
DIRECTION = np.column_stack((np.cos(np.pi*np.arange(8)/4), np.sin(np.pi*np.arange(8)/4)))


def geometry(layout):
    # Intrinsic support function and second moments of the three footprints.
    parts = []
    for a in layout:
        p = np.asarray(a)/CELL
        parts.extend(np.r_[(p@DIRECTION.T).max(0)-1, (p*p).mean(0), (p[:,0]*p[:,1]).mean(), len(a)-6])
    return np.array(parts, 'f')


def tool_features(poses, command, shapes):
    """Signed gaps to the target footprint along the contact face of the paddle."""
    b = len(poses)
    cmd = command.copy().astype(float)
    cmd[:, :4] -= np.tile(poses[:,0,:2],(1,2))
    rot = orient(poses[:,0])[:,:2,:2]
    offsets = np.empty((b,7,2))
    for i, layout in enumerate(shapes):
        tile = layout[0]
        offsets[i,:len(tile)] = tile
        offsets[i,len(tile):] = tile[0]
    world = offsets@rot.swapaxes(1,2)
    extent = abs(rot).sum(-1)*CELL*.5
    low_x = world[...,0]-extent[:,0:1]
    # Evaluate the leading face at three lateral positions along the path.
    alpha = np.array([.35,.65,1.])
    centers = cmd[:,1:2]+(cmd[:,3:4]-cmd[:,1:2])*alpha
    cross = centers[:,:,None]+np.linspace(-.026,.026,7)
    gap = abs(cross[...,None]-world[:,None,None,:,1])-extent[:,None,None,1:2]
    rear = np.min(low_x[:,None,None,:]+2*np.maximum(gap,0.),axis=-1)
    travel = cmd[:,0:1]+(cmd[:,2:3]-cmd[:,0:1])*alpha
    reach = np.clip((travel[...,None]+.012-rear)/.05,-2.,2.)
    cmd[:,:4] /= .05
    cmd[:,4] = (cmd[:,4]-.4)/.06
    return np.column_stack((np.ones(b),cmd,reach.reshape(b,-1))).astype('f')


def encode_push(s, command, shapes):
    z = np.zeros((len(s),3,13),'f')
    z[:,:,:7] = s[...,:7]
    z[:,:,:2] -= z[:,:1,:2].copy()
    x,_ = inputs(z[:,None],np.zeros((len(s),12,3,3),'f'))
    return x[:,0],tool_features(s,command,shapes)


def assemble(x, g, a):
    return np.column_stack((x.reshape(len(x),45),g,a)).astype('f')


def decode(s, delta, scale):
    delta = delta.reshape(len(s),-1,3,6)*scale
    p = s[:,None,:,:3]+delta[...,:3]
    q = Rotation.from_rotvec(delta[...,3:].reshape(-1,3)).as_matrix().reshape(*p.shape[:-1],3,3)
    rot = q@orient(s)[:,None]
    quat = Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat().reshape(*p.shape[:-1],4)
    return np.concatenate((p,quat),-1)


def run(x, u, model):
    return recurrent(x, u.reshape(len(x),-1,9), model, 'rnn','head')


def push(s, command, layout, model, final=True):
    if not len(s):
        raise ValueError('Empty action batch')
    x, a = encode_push(s, command, [layout]*len(s))
    g = np.broadcast_to(geometry(layout),(len(x),36))
    y = run(assemble(x,g,a),np.zeros((len(s),10,9),'f'),model)
    if final:
        return decode(s,y[:,-1:],TOOL)[:,0]
    return decode(s,y,TOOL)


def forecast(s, f, layout, model):
    x, u = inputs(s[:,None],f)
    g = np.broadcast_to(geometry(layout),(len(x),36))
    z = run(assemble(x[:,0],g,np.zeros((len(x),27),'f')),u,model)
    return decode(s,z,FREE)


def pack(src, dest):
    dest.mkdir(exist_ok=False,parents=True)
    for key in ('armval','armtrain','val','train'):
        with np.load(src/f'{key}.npz') as data:
            s,f = data['state'], data['force']
        np.testing.assert_allclose(s[:,0],sample(key)[0],atol=4.e-6)
        np.testing.assert_allclose(f,forces(key),atol=1.e-6)
        shapes = layouts(key,0,len(s))
        g = np.stack([geometry(shape) for shape in shapes])
        if key.startswith('arm'):
            initial, commands = tabletop(key)
            x, a = encode_push(initial, commands, shapes)
            target = s[:,STRIDE::STRIDE,:,:7]
            r = orient(target)@orient(initial)[:,None].swapaxes(-1,-2)
            rv = Rotation.from_matrix(r.reshape(-1,3,3)).as_rotvec().reshape(*r.shape[:-1])
            y = (np.concatenate((target[...,:3]-initial[:,None,:,:3],rv),-1)/TOOL).astype('f')
            np.savez_compressed(dest/f'{key}.npz',x=assemble(x,g,a),y=y)
        else:
            x,u = inputs(s,f)
            np.savez_compressed(dest/f'{key}.npz',x=x,g=g,u=u)
        print(key,len(s),flush=True)
        del s,f


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Pack 10 Hz training records')
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    pack(args.src,args.dest)
