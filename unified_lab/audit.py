"""Recompute V16 validation, free motion, markerless perception and Panda planning."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.audit import compare, read
from pose_lab.representation import matrices
from .model import FREE, TOOL, run, load
from .shapes import catalog, indices, DEV, TEST, LONG
from .score import evaluate, motion


def validate(root):
    trace = read(root/'model/train.json')
    best = min(trace['history'],key=lambda row: row['score'])
    net = load(root/'model/weights.npz')
    if (trace['selected']!=best['step'] or trace['steps']!=60000
            or trace['history'][-1]['step']!=trace['steps']
            or sum(a.size for a in net.values())!=trace['parameters']):
        raise ValueError('Selection or model trace mismatch')
    ids = set(range(len(catalog())))-set(DEV+TEST+LONG)
    for name,size in [('train',2304),('armtrain',9216)]:
        if set(indices(name).ravel())!=ids or len(ids)!=62:
            raise ValueError('Training and evaluation shapes are not disjoint')
        with np.load(root/f'training/{name}.npz') as z:
            if any(len(a)!=size or not np.isfinite(a).all() for a in z.values()):
                raise ValueError(f'Incomplete training inputs in {name}')
    with np.load(root/'training/val.npz') as z:
        x,u,g = z['x'],z['u'],z['g']
    anchor = np.column_stack((x[:,0].reshape(len(x),-1),g,np.zeros((len(x),27),'f')))
    y = run(anchor,u,net).reshape(len(x),-1,3,6)
    error = (y[...,:3]+x[:,:1,:,:3]-x[:,1:,:,:3])*FREE[:3]
    dist = np.linalg.norm(error,axis=-1).mean()*1000
    truth = matrices(x[...,3:9].astype(float))
    rel = truth[:,1:]@truth[:,:1].swapaxes(-1,-2)
    residual = (Rotation.from_rotvec(y[...,3:].reshape(-1,3)) *
                Rotation.from_matrix(rel.reshape(-1,3,3)).inv())
    angle = np.rad2deg(residual.magnitude()).mean()
    with np.load(root/'training/armval.npz') as z:
        dx = run(z['x'],np.zeros((len(z['x']),10,9),'f'),net).reshape(-1,10,3,6)-z['y']
        target = np.linalg.norm(dx[:,-1,0,:3]*TOOL[:3],axis=-1).mean()*1000
    np.testing.assert_allclose([dist,angle,target,dist+.6*angle+4*target],
        [best[k] for k in ('xyz_mm','angle_deg','target_mm','score')],atol=.005)
    return net


def audit(root):
    net = validate(root)
    result = evaluate(root,root/'data',root/'robot')
    result['spincheck'],_ = motion(root/'spincheck','spincheck',net)
    for name,computed in result.items():
        compare(computed,read(root/f'scores/{name}.json'),name)
    print('V16 verified. Shared checkpoint, 144 motion worlds, 24 RGB-D sequences, '
          '288 paddle actions and 36 pixel-to-command robot replays.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    audit(p.parse_args().root)
