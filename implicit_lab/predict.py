"""Generate frozen 10 Hz trajectories using the probe, start and planned forces only."""
import argparse
from pathlib import Path

import numpy as np
import torch
from object_lab.model import free_sensor, identify
from object_lab.observations import digest
from object_lab.score import save
from spatial_lab import model as prior
from unified_lab.shapes import catalog, offsets
from recursive_lab.pack import WEIGHTS
from .model import rollout, V23

KEYS = ('i25five','i25eight','i25cal')
SEEDS = ('model','seed7','seed8')
MODES = ('explicit','fixed','analytic','adaptive','seed7','seed8')


def inputs(root,key):
    w = prior.load(WEIGHTS)
    with np.load(root/f'data/{key}.npz') as d:
        ids = d['ids']
        if not np.all(ids==ids[:1]):
            raise ValueError('Mixed scene layouts')
        layout = [offsets(catalog()[i]) for i in ids[0]]
        z = identify(free_sensor(d['probe_state'],d['probe_force']),w,len(layout))
        return d['state0'],d['force'],layout,w,z


def hashes(root,key):
    paths = dict(source=root/f'data/{key}.npz',v21=WEIGHTS,v23=V23)
    paths.update({name:root/name/'weights.npz' for name in SEEDS})
    return {name:digest(p) for name,p in paths.items()}


def forecasts(root,key,device,first_only=False):
    s,f,layout,base,z = inputs(root,key)
    if first_only:
        f = f[:,:12]
    if key!='i25cal':
        yield 'v21',prior.forecast(s,f,layout,base,z)[0].astype('f'),{}
    for name in MODES:
        if key=='i25cal' and name in ('explicit','fixed','analytic'):
            continue
        seed = name if name in SEEDS else 'model'
        mode = 'adaptive' if name in SEEDS else name
        pred,stats = rollout(s,f,layout,prior.load(root/seed/'weights.npz'),z,
                             mode,stats=True,device=device)
        yield name,pred.astype('f'),stats


def generate(root,key,device):
    folder = root/'predictions'
    folder.mkdir(exist_ok=True)
    names,summary = {},{}
    for name,pred,stats in forecasts(root,key,device):
        print(key,name,pred.shape,stats,flush=True)
        names[name],summary[name] = pred,stats
    dest = folder/f'{key}.npz'
    np.savez_compressed(dest,**names)
    save(dest.with_suffix('.json'),dict(split=key,inputs=hashes(root,key),device=device,
         torch=str(torch.__version__),hz=10,stats=summary,sha256=digest(dest)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    cli.add_argument('--keys',nargs='+',choices=KEYS,default=KEYS)
    args = cli.parse_args()
    for key in args.keys:
        generate(args.root,key,args.device)
