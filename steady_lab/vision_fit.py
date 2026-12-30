"""Train V154 on clean and perturbed V148 image histories. Hold every V152 layout out."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import vision
from .vision_noise import archive,SETTINGS

REPORT = vision.ROOT/'fit.json'


def collect(sequences):
    """Extract causal rows before attaching the physical center at the exposure tick."""
    rows = []
    missing = frames = 0
    blank = dict(coef=np.zeros((vision.N,2)),floor=np.zeros((vision.GROUPS,2)))
    for start,cmd,frameset in sequences:
        f = vision.Filter(blank)
        for tick,y,truth in frameset:
            f.update(y,start,cmd,tick)
            frames += 1
            visible = np.isfinite(y).all(1)
            missing += int((~visible).sum())
            if visible.any():
                raw,base,label = [1000.*p[visible,:2].astype(float) for p in (y,f.base,truth)]
                x,group = f.rows
                rows.append(dict(raw=raw,base=base,label=label,x=x,group=group,
                                 var=f.parent.var[visible]))
    if not rows:
        raise ValueError('No visible estimates')
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return dict(data,frames=frames,missing=missing)


def fit(clean,randomized=None):
    records = [clean] if randomized is None else [clean,randomized]
    def join(key):
        return np.concatenate([d[key] for d in records])
    x,raw,base,y,group = (join(k) for k in ('x','raw','base','label','group'))
    if len(x)==0 or not np.isfinite(np.column_stack((x,raw,base,y))).all():
        raise ValueError('Invalid training samples')
    w = np.ones((len(x),1))
    for _ in range(6):
        lhs = x.T@(x*w)+8.*np.eye(vision.N)
        coef = np.linalg.solve(lhs,x.T@((y-base)*w))
        residual = y-vision.correction(raw,base,x,coef)
        w = np.minimum(1.,.3/np.maximum(np.linalg.norm(residual,axis=1,keepdims=True),1.e-9))
    # Shrink sparse groups towards the pooled coordinate errors. This estimates
    # ordinary registration uncertainty, not the probability of object swaps.
    square = np.clip(residual,-1.,1.)**2
    pooled = square.mean(axis=0)
    floor = []
    for k in range(vision.GROUPS):
        subset = square[group==k]
        floor.append((subset.sum(axis=0)+20.*pooled)/(len(subset)+20.))
    return dict(coef=coef,floor=np.maximum(floor,1.e-4))


def summary(data,net,control):
    x,raw,base,target,g,var = (data[k] for k in ('x','raw','base','label','group','var'))
    def score(estimate,variance=None):
        err = np.linalg.norm(estimate-target,axis=1)
        out = dict(mean_mm=float(err.mean()),p95_mm=float(np.percentile(err,95)),over_2mm=int((err>2.).sum()))
        if variance is not None:
            sigma = np.sqrt(variance.sum(1))
            out.update(mean_sigma_mm=float(sigma.mean()),outside_2sigma=int((err>2.*sigma).sum()))
        return out
    def corrected(model):
        return score(vision.correction(raw,base,x,model['coef']),np.maximum(var,model['floor'][g]))
    return dict(frames=data['frames'],visible=len(x),missing=data['missing'],raw=score(raw),
                v149=score(base,var),clean_only=corrected(control),v154=corrected(net))


def train():
    clean,randomized,info = archive('train')
    a,b = collect(clean),collect(randomized)
    net,control = fit(a,b),fit(a)
    training = dict(**info,clean=summary(a,net,control),randomized=summary(b,net,control))
    print('V148 training',training['clean'],training['randomized'],flush=True)
    clean,randomized,info = archive('holdout')
    if training['sources'].keys() & info['sources'].keys():
        raise ValueError('Duplicate archive source')
    holdout = dict(**info,clean=summary(collect(clean),net,control),
                   randomized=summary(collect(randomized),net,control))
    print('V152 holdout',holdout['clean'],holdout['randomized'],flush=True)
    return net,dict(training=training,holdout=holdout,settings=SETTINGS,
                    parent=digest(vision.previous.WEIGHTS))


def main(publish=False):
    if publish and (vision.WEIGHTS.exists() or REPORT.exists()):
        raise FileExistsError(vision.ROOT)
    net,out = train()
    if publish:
        vision.ROOT.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(vision.WEIGHTS,**net)
    for key,arr in vision.load().items():
        np.testing.assert_allclose(arr,net[key],atol=1.e-9,rtol=0.)
    report = dict(out,weights=digest(vision.WEIGHTS))
    if publish:
        save(REPORT,report)
    else:
        compare(report,read(REPORT),'V154 RGB-D randomization')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    main(**vars(cli.parse_args()))
