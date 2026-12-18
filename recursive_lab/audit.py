"""Reproduce V23/V24 checkpoint selection, test metrics and executed commands."""
import argparse
from pathlib import Path

import numpy as np
import torch
from pose_lab.audit import compare, read
from object_lab.observations import digest
from spatial_lab.model import load
from .engine import Engine, transform, mv
from .model import network
from .score import KEYS, evaluate
from .settling import evaluate as settling
from .blend import evaluate as blend
from .train import dataset


@torch.no_grad()
def selection(root):
    from .pack import load as training
    training(root/'training','r23train')
    val,dev,events = dataset(root/'training','r23val','cpu')
    hits = events[torch.linspace(0,len(events)-1,240).long()]
    rows = torch.cat((torch.arange(24),hits[:,0]))
    ticks = torch.cat((torch.zeros(24,dtype=torch.long),(hits[:,1]-2).clamp(0,2868)))
    shape = tuple(t[rows] for t in dev)
    p,r,v,omega = (x[rows,ticks] for x in val[:4])
    initial = p,r,v,mv(transform(r,shape[-2]),omega)
    for name in ('model','control'):
        trace = read(root/name/'train.json')
        best = min(trace['history'],key=lambda x:x['score'])
        if (trace['selected']!=best['step'] or trace['steps']!=5760 or trace['history'][-1]['step']!=5760
                or trace['seed']!=23024 or trace['horizon']!=6 or trace['streams']!=40
                or trace.get('reset',False)!=(name=='control')):
            raise ValueError(f'Unexpected training protocol in {name}')
        weights = load(root/name/'weights.npz')
        if sum(x.size for x in weights.values())!=trace['parameters']:
            raise ValueError('Parameter count mismatch')
        net = network(weights).float()
        engine = Engine(4,'cpu')
        state = initial
        for k in range(12):
            state = engine.step(state,val[4][rows,ticks+k],shape,net)
        pos,R,_,L = state
        mm = (pos-val[0][rows,ticks+12]).norm(dim=-1).mean()*1000.
        tr = (R*val[1][rows,ticks+12]).sum((-1,-2))
        angle = torch.rad2deg(torch.acos(((tr-1)*.5).clamp(-1,1))).mean()
        spin = (mv(transform(R,shape[-1]),L)-val[3][rows,ticks+12]).norm(dim=-1).mean()
        actual = np.array([mm.item(),angle.item(),spin.item()])
        print(name,best['step'],actual,flush=True)
        # Single precision GPU and CPU can select different tied features.
        np.testing.assert_allclose(actual,[best[k] for k in ('mm','deg','spin')],rtol=0.,atol=.05)


def audit(root,keys):
    torch.set_num_threads(1)
    for rel,sha in read(root/'sources.json').items():
        if digest(root/rel)!=sha:
            raise ValueError(f'Changed input {rel}')
    for key in keys:
        if key=='training':
            selection(root)
        else:
            extra = {'settling':settling,'blend':blend}
            actual = extra[key](root) if key in extra else evaluate(root,key)
            compare(actual,read(root/f'scores/{key}.json'),key)
        print('Recomputed',key,flush=True)


if __name__=='__main__':
    all_keys = ('training',*KEYS,'settling','blend')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--keys',choices=all_keys,nargs='+',default=all_keys)
    args = parser.parse_args()
    audit(args.root,args.keys)
