"""Independent scoring of fixed forecasts, calibration worlds, camera and arm traces."""
from argparse import ArgumentParser
from pathlib import Path
import math

import numpy as np
import torch

from constrained_lab.separate import repair
from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.model import CENTER, WIDTH
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from pose_lab.score import distance, project, window
from recursive_lab.blend import blend
from spatial_lab import model as prior
from spatial_lab.score import impacts, summarize
from .predict import KEYS, MODES, inputs, hashes
from .model import V23

TEST = KEYS[:2]
FIELDS = ('xyz_mm','angle_deg')
HEADS = ('adaptive','seed7','seed8')
SCORES = (*TEST,'uncertainty','local','vision','robot','guard','geometry')


def read_archive(root,key):
    path = root/f'predictions/{key}.npz'
    meta = read(path.with_suffix('.json'))
    if (meta['sha256']!=digest(path) or meta['inputs']!=hashes(root,key)
            or meta['split']!=key or meta['hz']!=10):
        raise ValueError(f'Stale forecast archive for {key}')
    expected = set(HEADS if key=='i25cal' else ('v21',*MODES))
    with np.load(path) as d:
        if set(d.files)!=expected or set(meta['stats'])!=expected:
            raise ValueError(f'Incomplete methods for {key}')
        raw = {k:d[k].astype('d') for k in d.files}
    s,f,layout,base,z = inputs(root,key)
    shape = (len(s),f.shape[1]//12,len(layout),7)
    for name,x in raw.items():
        if x.shape!=shape or not np.isfinite(x).all():
            raise ValueError(f'Invalid forecast for {name}')
        np.testing.assert_allclose(np.linalg.norm(x[...,3:],axis=-1),1.,atol=2e-5)
        if name not in ('explicit','v21'):
            stat = meta['stats'][name]
            n = shape[0]*shape[1]*6
            if (stat['steps']!=n or not 0<=stat['refined']<=n or stat['solves']!=n+stat['refined']
                    or not 0<=stat['unconverged']<=stat['solves']):
                raise ValueError('Invalid substep counters')
    if 'v21' not in raw:
        raw['v21'] = prior.forecast(s,f,layout,base,z)[0].astype('f').astype('d')
    return raw,layout,z,meta


def average(heads):
    """Position mean and antipodally invariant chordal rotation mean."""
    x = np.stack(heads,axis=-2).astype('d')
    q = x[...,3:]
    q /= np.linalg.norm(q,axis=-1,keepdims=True)
    _,v = np.linalg.eigh(q.swapaxes(-1,-2)@q)
    return np.concatenate((x[...,:3].mean(-2),v[..., -1]),-1)


def combined(raw,layout,z):
    mass = CENTER[0]+WIDTH[0]*z[...,0].clip(-1.,1.)
    def readout(x):
        return repair(project(blend(raw['v21'],x,'24','24'),layout),layout,mass)
    mean = average([raw[k] for k in HEADS])
    return readout,mean,readout(mean)


def dynamics(root,key):
    meta = validate(root/'data',key)
    raw,layout,z,archive = read_archive(root,key)
    readout,mean,ensemble = combined(raw,layout,z)
    with np.load(root/f'data/{key}.npz') as d:
        truth,pair = d['state'][:,12::12,:,:7],d['pair']
    first,second,events = window(pair),window(pair,True),impacts(pair)
    predictions = dict(raw,raw_mean=mean,v24=readout(raw['explicit']),
                       single=readout(raw['adaptive']),ensemble=ensemble)
    rows = {}
    for name,p in predictions.items():
        row = summarize(p,truth,layout,first,second,events,False)
        print(key,name,*(round(row[k]['mean'],3) for k in FIELDS),
              round(row['impacts']['2']['angle_deg'],3),flush=True)
        rows[name] = row
    contrasts = {}
    for a,b in [('explicit','adaptive'),('fixed','adaptive'),('analytic','adaptive'),
                ('adaptive','raw_mean'),('v21','ensemble'),('v24','single'),
                ('single','ensemble'),('v24','ensemble')]:
        old,new = rows[a],rows[b]
        diff = {k:paired(old[k]['per_world'],new[k]['per_world']) for k in FIELDS}
        for n in ('2','4','8','12'):
            if n in new['impacts']:
                diff[f'impact_{n}_deg'] = paired(old['impacts'][n]['by_world_deg'],
                                                  new['impacts'][n]['by_world_deg'])
        contrasts[a+'_vs_'+b] = diff
    return dict(capture=meta,archive=archive['sha256'],methods=rows,paired=contrasts,
                repeat_worlds=len(second[0]))


def blocks(x):
    return x.reshape(len(x),-1,60,x.shape[-1]).mean((2,3))


def block_values(root,key):
    raw,layout,z,_ = read_archive(root,key)
    _,mean,output = combined(raw,layout,z)
    deviations = np.array([distance(raw[k],mean) for k in HEADS])
    # Both disagreement and the calibrated bound are fixed before seeing labels.
    scales = [10.+np.sqrt(blocks(x)) for x in (deviations**2).mean(0)]
    with np.load(root/f'data/{key}.npz') as d:
        errors = [blocks(x) for x in distance(output,d['state'][:,12::12,:,:7])]
    return dict(zip(FIELDS,zip(errors,scales)))


def bound(calibration,test,scaled):
    e,s = calibration
    y,t = test
    if not scaled:
        s,t = np.ones_like(s),np.ones_like(t)
    rank = math.ceil(.90*(len(e)+1))
    if rank>len(e):
        raise ValueError('Too few calibration worlds')
    q = np.sort(e/s,axis=0)[rank-1]
    upper = t*q[np.minimum(np.arange(y.shape[1]),len(q)-1)]
    def metric(which):
        exact,limit = y[:,which],upper[:,which]
        return dict(coverage=float(np.mean(exact<=limit)),mean_upper=float(limit.mean()),
                    mean_error=float(exact.mean()),hits=int((exact<=limit).sum()),n=int(exact.size))
    result = metric(slice(None))
    result.update(rank=rank,quantile=q.tolist(),in_range=metric(slice(0,len(q))),
                  blocks=[dict(end_s=(i+1)*6,**metric(i)) for i in range(y.shape[1])],
                  observed=y.tolist(),upper=upper.tolist())
    if y.shape[1]>len(q):
        result['extrapolated'] = metric(slice(len(q),None))
    return result


def uncertainty(root):
    cal = validate(root/'data','i25cal')
    scores = dict(calibration=cal,nominal=.90,block_seconds=6,scale_floor=10.)
    reference = block_values(root,'i25cal')
    for key in TEST:
        values = block_values(root,key)
        scores[key] = {field:{label:bound(reference[field],values[field],flag)
                              for label,flag in [('horizon',False),('ensemble',True)]}
                       for field in FIELDS}
    return scores


def evaluate(root,key):
    torch.set_num_threads(1)
    if key in TEST:
        return dynamics(root,key)
    if key=='uncertainty':
        return uncertainty(root)
    if key=='local':
        from .local import evaluate
        return evaluate(root)
    if key=='vision':
        from .vision import evaluate
        return evaluate(root)
    if key=='geometry':
        from .geometry import diagnose
        return diagnose(root)
    if key=='guard':
        from .guard_score import evaluate_both
    elif key=='robot':
        from .arm_score import evaluate_both
    else:
        raise ValueError(key)
    return evaluate_both(root/key,V23)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--keys',nargs='+',choices=SCORES,default=SCORES)
    args = cli.parse_args()
    for key in args.keys:
        save(args.root/f'scores/{key}.json',evaluate(args.root,key))
        print(key,'complete',flush=True)
