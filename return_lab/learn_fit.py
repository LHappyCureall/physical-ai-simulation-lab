"""V47 supervised residual learning from executed episodes and model continuations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from object_lab.score import save
from passage_lab import policy as v45
from passage_lab.policy_fit import HEADS
from pose_lab.audit import compare, read
from steer_lab.viability_fit import metrics
from . import learn, learn_data


PENALTIES = (16.,64.,256.,1024.)
SEED = 47093


def optimize(z, offset, target, weights, penalty):
    """Use summed weighted cross entropy. V45 supplies fixed prior log odds."""
    def loss(theta):
        w = theta[:-1]
        score = offset+z@w+theta[-1]
        error = weights*(expit(score)-target)
        objective = weights@(np.logaddexp(0.,score)-target*score)
        return objective+.5*penalty*(w@w), np.r_[z.T@error+penalty*w,error.sum()]
    result = minimize(loss,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B',
                      options=dict(maxiter=500,ftol=1.e-12))
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def fit(data, use_branches):
    x,y,part,f,w = (data[k] for k in ('x','y','part','finalist','weight'))
    real = f == -1
    observed = (part == 0) & real
    train = (part == 0) & (real | use_branches)
    valid = (part == 1) & real
    mean,std = x[observed].mean(0),x[observed].std(0).clip(1.e-6)
    z = ((x-mean)/std).clip(-3.5,3.5)
    selected,sweep = [],{}
    for h,key in enumerate(HEADS):
        prior = x[:,v45.WIDTH+h]
        options = np.stack([optimize(z[train],prior[train],y[train,h],w[train],lam)
                            for lam in PENALTIES])
        preds = expit(prior[valid,None]+z[valid]@options[:,:-1].T+options[:,-1])
        scores = ((preds-y[valid,h,None])**2).mean(0)
        idx = int(np.argmin(scores))
        selected.append(options[idx])
        sweep[key] = dict(brier=scores.tolist(),penalty=PENALTIES[idx])
    theta = np.stack(selected,axis=1)
    return dict(**learn_data.base(),mean=mean,std=std,w=theta[:-1],b=theta[-1]),sweep


def counts(data,index,part):
    labels = index['episodes']
    selected = [record for record in labels if record['part'] == learn_data.PARTS[part]]
    mask = data['part'] == part
    real = mask & (data['finalist'] == -1)
    synthetic = mask & ~real
    failure = ~np.array([row['success'] for row in labels])[data['episode']]
    branches = {}
    for k in range(1,5):
        choose = (data['stroke'] == k) & synthetic
        branches[str(k+1)] = dict(total=int(choose.sum()), from_failures=int((choose & failure).sum()))
    return dict(layouts=len({r['group'] for r in selected}), episodes=len(selected),
                joint_passes=sum(r['success'] for r in selected), short=sum(r['undershoot'] for r in selected),
                executed=int(real.sum()), executed_from_failures=int((real & failure).sum()),
                model_only=int(synthetic.sum()), model_from_failures=int((synthetic & failure).sum()),
                model_weight=float(data['weight'][synthetic].sum()), model_by_push=branches)


def differences(y, probs, groups):
    ix,gid = np.unique(groups,return_inverse=True)
    draws = np.random.default_rng(SEED).integers(len(ix),size=(5000,len(ix)))
    n = np.bincount(gid)[draws].sum(1)
    change = {}
    for name in ('v45','executed'):
        delta = (probs[name]-y)**2-(probs['branches']-y)**2
        change[name] = {}
        for h,key in enumerate(HEADS):
            boot = np.bincount(gid,weights=delta[:,h])[draws].sum(1)/n
            change[name][key] = dict(mean=float(delta[:,h].mean()),
                                     ci95=np.percentile(boot,[2.5,97.5]).tolist())
    return change


def train(data,index):
    x,y,part,group = (data[k] for k in ('x','y','part','group'))
    real = data['finalist'] == -1
    if (not np.isin(y[real],[0.,1.]).all() or np.any((y < 0.) | (y > 1.))
            or not np.isfinite(x).all() or not np.isfinite(y).all() or not real.any()
            or any(np.unique(part[group == g]).size != 1 for g in np.unique(group))):
        raise ValueError('Invalid labels, features or partitions')
    report = dict(features=learn.NAMES,penalties=PENALTIES,sweep={},deployed='branches',
                  seed=SEED,bootstrap=5000)
    models = {}
    predictions = dict(v45=expit(x[:,v45.WIDTH:v45.WIDTH+2]))
    for name in ('executed','branches'):
        models[name],report['sweep'][name] = fit(data,name == 'branches')
        predictions[name] = learn.probabilities(models[name],x)
    for i,label in enumerate(learn_data.PARTS):
        mask = real & (part == i)
        measured = y[mask]
        p = {name:pred[mask] for name,pred in predictions.items()}
        scores = {name:{key:metrics(measured[:,h],prob[:,h]) for h,key in enumerate(HEADS)}
                  for name,prob in p.items()}
        report[label] = dict(**counts(data,index,i),scores=scores)
        if i == 2:
            report[label]['branch_brier_reduction'] = differences(measured,p,group[mask])
    return models,report


def audit(dst,publish=False):
    names = ['weights.npz','executed.npz','samples.npz','records.json','scores.json']
    if publish and any((dst/name).exists() for name in names):
        raise FileExistsError('Choose an unused replay folder')
    data,index = learn_data.collect()
    models,report = train(data,index)
    text = {'records.json':index,'scores.json':report}
    arrays = {'weights.npz':models['branches'],'executed.npz':models['executed'],'samples.npz':data}
    for name,value in text.items():
        if publish:
            save(dst/name,value)
        else:
            compare(value,read(dst/name),name)
    for name,value in arrays.items():
        if publish:
            np.savez_compressed(dst/name,**value)
        else:
            with np.load(dst/name,allow_pickle=False) as z:
                if set(z.files) != value.keys():
                    raise ValueError('Missing or unexpected replay fields')
                for key,v in value.items():
                    np.testing.assert_allclose(z[key],v,rtol=1.e-5,atol=1.e-7)
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('dst',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(audit(args.dst,args.publish)['test'])
