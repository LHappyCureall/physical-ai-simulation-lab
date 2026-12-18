"""Check V25 and V26 training, replay the forecasts, and recompute independent scores."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from object_lab.observations import digest
from pose_lab.audit import compare,read
from pose_lab.score import distance
from .predict import KEYS,forecasts
from .score import SCORES,evaluate,read_archive
from .selection import selection

CHECKS = ('training','forecasts',*SCORES)


def check_forecasts(root,full):
    for key in KEYS:
        raw,_,_,meta = read_archive(root,key)
        for name,pred,stats in forecasts(root,key,'cuda' if full else 'cpu',first_only=not full):
            target = raw[name] if full else raw[name][:,:1]
            xyz,deg = distance(pred.astype('d'),target)
            if np.max(xyz)>1.e-3 or np.max(deg)>1.e-3:
                raise ValueError(f'{key} {name} trajectory mismatch {xyz.max()} mm {deg.max()} deg')
            if full:
                compare(stats,meta['stats'][name],f'{key}.{name}')
            print('Replayed',key,name,pred.shape[1],'frames',flush=True)


def audit(root,checks,full=False):
    torch.set_num_threads(1)
    for rel,expected in read(root/'sources.json').items():
        if digest(root/rel)!=expected:
            raise ValueError(f'Changed source {rel}')
    for key in checks:
        if key=='training':
            selection(root)
        elif key=='forecasts':
            check_forecasts(root,full)
        else:
            compare(evaluate(root,key),read(root/f'scores/{key}.json'),key)
        print('Verified',key,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--keys',nargs='+',choices=CHECKS,default=CHECKS)
    cli.add_argument('--full-cuda',action='store_true',help='Replay all trajectories on matching hardware')
    args = cli.parse_args()
    audit(args.root,args.keys,args.full_cuda)
