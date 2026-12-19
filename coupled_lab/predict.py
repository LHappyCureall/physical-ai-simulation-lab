"""Archive open-loop trajectories without reading states beyond the initial condition."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from implicit_lab.predict import inputs
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from recursive_lab.pack import WEIGHTS
from spatial_lab.model import load
from .model import rollout,V25

KEYS = ('i27five','i27eight')
CONFIRM = 'i27confirm'
METHODS = ('v25','analytic','scalar','block','adaptive','control')


def checkpoint(root,name):
    if name=='analytic':
        return None
    if name=='v25':
        return V25
    return root/('control' if name=='control' else 'model')/'weights.npz'


def source(root,key):
    return root/'confirm' if key==CONFIRM else root


def hashes(root,key,name):
    weights = checkpoint(root,name)
    return dict(source=digest(source(root,key)/f'data/{key}.npz'),encoder=digest(WEIGHTS),
                weights=None if weights is None else digest(weights))


def run(root,key,name,device,short=False):
    s,f,layout,_,z = inputs(source(root,key),key)
    weights = checkpoint(root,name)
    w = None if weights is None else load(weights)
    pred,info = rollout(s,f[:,:12] if short else f,layout,w,z,
                        'adaptive' if name=='control' else name,stats=True,device=device)
    return pred.astype('f'),info


def generate(root,key,name,device):
    path = root/'predictions'/f'{key}_{name}.npz'
    path.parent.mkdir(exist_ok=True)
    pred,info = run(root,key,name,device)
    np.savez_compressed(path,poses=pred)
    save(path.with_suffix('.json'),dict(method=name,split=key,hz=10,stats=info,device=device,
         torch=str(torch.__version__),inputs=hashes(root,key,name),sha256=digest(path)))
    print(key,name,pred.shape,info,flush=True)


def archived(root,key,name,shape):
    path = root/'predictions'/f'{key}_{name}.npz'
    row = read(path.with_suffix('.json'))
    if (row['sha256']!=digest(path) or row['inputs']!=hashes(root,key,name)
            or row['method']!=name or row['split']!=key or row['hz']!=10):
        raise ValueError('Forecast or source changed')
    with np.load(path) as f:
        pred = f['poses'].astype('d')
    if pred.shape!=shape or not np.isfinite(pred).all():
        raise ValueError('Invalid pose archive')
    np.testing.assert_allclose(np.linalg.norm(pred[...,3:],axis=-1),1.,atol=2.e-5)
    info = row['stats']
    if (info['solves']!=shape[0]*shape[1]*6 or info['steps']!=info['solves']
            or not 0<=info['unconverged']<=info['loose']<=info['solves']):
        raise ValueError('Invalid iteration counts')
    return pred,row


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    cli.add_argument('--keys',choices=(*KEYS,CONFIRM),nargs='+',default=KEYS)
    cli.add_argument('--methods',choices=METHODS,nargs='+',default=METHODS)
    args = cli.parse_args()
    for key in args.keys:
        for name in args.methods:
            generate(args.root,key,name,args.device)
