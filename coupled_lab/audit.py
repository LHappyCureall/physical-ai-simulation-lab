"""Independently replay V27–V28 checkpoints, dynamics, visual updates and actions."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from object_lab.observations import digest
from pose_lab.audit import compare,read
from pose_lab.score import distance
from implicit_lab.predict import inputs
from . import predict,score,selection

CHECKS = ('training','forecasts',*score.KEYS)


def replay(root,full=False):
    for key in (*predict.KEYS,predict.CONFIRM):
        s,f,layout,_,_ = inputs(predict.source(root,key),key)
        shape = (len(s),f.shape[1]//12,len(layout),7)
        for name in (('v25','adaptive') if key==predict.CONFIRM else predict.METHODS):
            truth,meta = predict.archived(root,key,name,shape)
            pred,info = predict.run(root,key,name,meta['device'] if full else 'cpu',short=not full)
            xyz,angle = distance(pred.astype('d'),truth[:,:pred.shape[1]])
            if xyz.max()>1.e-3 or angle.max()>1.e-3:
                raise ValueError(f'Forecast mismatch {key} {name} {xyz.max()} mm {angle.max()} deg')
            if full:
                compare(info,meta['stats'],f'{key}.{name}')
            print('Replayed',key,name,pred.shape[1],'frames',flush=True)


def audit(root,keys,full=False):
    torch.set_num_threads(1)
    for path,expected in read(root/'sources.json').items():
        if digest(root/path)!=expected:
            raise ValueError(f'Changed input {path}')
    for key in keys:
        if key=='training':
            selection.selection(root)
        elif key=='forecasts':
            replay(root,full)
        else:
            compare(score.evaluate(root,key),read(root/f'scores/{key}.json'),key)
        print('Verified',key,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--keys',nargs='+',choices=CHECKS,default=CHECKS)
    cli.add_argument('--full',action='store_true',help='Regenerate all open-loop steps instead of the first 100 ms')
    args = cli.parse_args()
    audit(args.root,args.keys,args.full)
