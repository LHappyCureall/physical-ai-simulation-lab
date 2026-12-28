"""Fit regularized cumulative inclination logits from measured V100–V116 episodes."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from tandem_lab.learn_data import load
from . import robot,tip

THRESHOLDS = (5.,15.,45.)


def archive():
    groups,inputs = [],{}
    for bench in (robot.v100,robot.v104,robot.v108,robot.v112,robot.v116):
        base = bench.ROOT
        expected = read(base/'scores/sources.json')
        for s in robot.FAMILIES:
            for i in range(27):
                for mode in bench.BLOCKS['paired'][2]:
                    log,z = load(base/f'paired/{s}/{mode}-{i:03d}',inputs,base,expected)
                    if (log['split'],log['case'],log['mode'])!=(s,i,mode):
                        raise ValueError('Mismatched data')
                    for k in range(1,len(z['actions'])):
                        p = log['plans'][k]
                        h = p['horizon']
                        f = h['finalists'][h['selected']]
                        cmd = np.asarray(f['commands'][:1])
                        if not f['feasible'] or np.max(abs(cmd[0]-z['actions'][k]))>1.e-7:
                            raise ValueError('Unexecuted forecast')
                        x = tip.features(z['observed'][k],cmd,np.array(f['path'][:1]),p['estimated_friction'])
                        lo,hi = z['ticks'][k:k+2]
                        y = tip.inclination(z['state'][lo:hi+1,:,3:7].astype(float)).max(0)
                        groups.append((i,x[0],y))
    return (*map(np.array,zip(*groups)),inputs)


def fit(x,y):
    # Penalized logistic regressions, with weak smoothing on the intercept for sparse events.
    mean,scale = x.mean(0),np.maximum(x.std(0),.15)
    a = np.column_stack((np.ones(len(x)),(x-mean)/scale))
    penalty = np.diag([.15]+[25.]*x.shape[1])
    w = np.zeros((a.shape[1],len(THRESHOLDS)))
    for j,level in enumerate(THRESHOLDS):
        b = (y>=level).astype(float)
        for _ in range(26):
            z = w[:,j]
            p = 1./(1.+np.exp(-(a@z).clip(-30.,30.)))
            h = a.T@((p*(1.-p))[:,None]*a)+penalty
            d = np.linalg.solve(h,a.T@(p-b)+penalty@z)
            z -= d
            if np.linalg.norm(d)<1.e-10:
                break
    return dict(mean=mean,scale=scale,weights=w[1:],bias=w[0])


def run(publish=False):
    ix,x,y,sources = archive()
    train = ix<22
    model = fit(x[train].reshape(-1,x.shape[-1]),y[train].ravel())
    metrics = {}
    for name,mask in (('fit',train),('holdout',~train)):
        truth = y[mask,:,None]>=THRESHOLDS
        p = tip.probabilities(model,x[mask])
        metrics[name] = dict(strokes=int(mask.sum()),events=truth.sum((0,1)).tolist(),
              brier=((truth-p)**2).mean((0,1)).tolist(),mean=p.mean((0,1)).tolist(),
              p99_deg=float(np.percentile(y[mask],99)),max_deg=float(y[mask].max()))
    if publish:
        with robot.TIP.open('xb') as f:
            np.savez(f,**model)
    check = tip.load()
    for k,v in model.items():
        np.testing.assert_allclose(v,check[k],rtol=1.e-7,atol=1.e-9)
    result = dict(weights=digest(robot.TIP),sources=sources,thresholds_deg=list(THRESHOLDS),metrics=metrics)
    path = robot.TIP.with_suffix('.json')
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'Tip training')
    print(metrics)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
