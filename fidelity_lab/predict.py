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
from coupled_lab.model import rollout

from .train import BASE

KEYS = ('f33five', 'f33eight', 'f33confirm')
METHODS = ('v31', 'control', 'full')


def checkpoint(root, name):
    if name not in METHODS:
        raise ValueError(name)
    if name == 'v31':
        return BASE
    return root/('control' if name == 'control' else 'model')/'weights.npz'


def weights(root, name):
    state = load(checkpoint(root, name))
    if not any(k.startswith('spin.') for k in state):
        raise ValueError('Expected a checkpoint with a spin correction')
    return state


def source(root, key):
    return root/'confirm' if key == 'f33confirm' else root


def hashes(root, key, name):
    return dict(source=digest(source(root, key)/f'data/{key}.npz'), encoder=digest(WEIGHTS),
                weights=digest(checkpoint(root, name)), use_spin=True)


def run(root, key, name, device, short=False):
    if key not in KEYS:
        raise ValueError(key)
    s, f, layout, _, z = inputs(source(root, key), key)
    state = weights(root, name)
    pred, info = rollout(s, f[:, :12] if short else f, layout, state, z,
                         'adaptive', stats=True, device=device)
    return pred.astype('f'), info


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
            or not 0<=info['outer']<=5*info['solves']
            or not info['outer']<=info['inner']<=6*info['outer']
            or not 0<=info['unconverged']<=info['loose']<=info['solves']):
        raise ValueError('Invalid iteration counts')
    return pred,row


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=('cuda','cpu'),default='cpu')
    cli.add_argument('--keys',choices=KEYS,nargs='+',default=KEYS)
    cli.add_argument('--methods',choices=METHODS,nargs='+',default=METHODS)
    args = cli.parse_args()
    for key in args.keys:
        for name in args.methods:
            generate(args.root,key,name,args.device)
