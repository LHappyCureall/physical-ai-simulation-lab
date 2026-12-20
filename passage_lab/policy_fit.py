"""Paired failure ranking and calibrated binary forecasts on prior Franka logs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.residual import wrap, yaw
from steer_lab.viability_fit import metrics
from . import policy as net
from .policy_data import PARTS, collect


PENALTIES = (4., 16., 64.)
PAIR_WEIGHT = 4.
HEADS = ('joint', 'undershoot')
SEED = 45088


def pairs(data):
    """Keep only nearby states at a common decision index on a common layout."""
    ids = []
    group, k = data['group'], data['stroke']
    for i in range(len(k)):
        for j in np.flatnonzero((group[:i] == group[i]) & (k[:i] == k[i])):
            a, b = data['state'][[i, j]]
            if np.linalg.norm(a[:, :2]-b[:, :2], axis=1).max() > .003:
                continue
            if np.abs(wrap(yaw(a)-yaw(b))).max() > np.deg2rad(5.):
                continue
            c, d = data['command'][[i, j]]
            if np.linalg.norm(c[:4]-d[:4]) < .003:
                continue
            ids.append((i, j))
    return np.asarray(ids, dtype=int).reshape(-1, 2)


def head(x, y, pair, lam, strength):
    """Cross-entropy on executed choices and Bradley–Terry on paired outcomes."""
    a, b = pair.T
    keep = y[a] != y[b]
    dx = x[a[keep]]-x[b[keep]]
    target = y[a[keep]]

    def objective(theta):
        w, bias = theta[:-1], theta[-1]
        z = x@w+bias
        u = dx@w
        error = expit(z)-y
        pair_loss = np.sum(np.logaddexp(0., u)-u*target)
        loss = np.sum(np.logaddexp(0., z)-z*y)+.5*lam*(w@w)+strength*pair_loss
        grad = x.T@error+lam*w+strength*dx.T@(expit(u)-target)
        return loss, np.r_[grad, error.sum()]

    result = minimize(objective, np.zeros(x.shape[1]+1), method='L-BFGS-B', jac=True,
                      options=dict(ftol=1.e-12, maxiter=400))
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def calibration(z, y):
    # Validation-only shrinkage toward the original logits.
    def objective(theta):
        scores = z*theta[0]+theta[1]
        error = expit(scores)-y
        d = theta-[1., 0.]
        return (np.sum(np.logaddexp(0., scores)-scores*y)+2.*(d@d),
                np.r_[error@z,error.sum()]+4.*d)
    result = minimize(objective, np.array([1.,0.]), method='L-BFGS-B', jac=True,
                      bounds=((0., 3.), (-2., 2.)))
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def fit(x, y, parts, pair, width, strength):
    train, valid = parts == 0, parts == 1
    mean, std = x[train].mean(0), x[train].std(0).clip(1.e-6)
    z = ((x[:, :width]-mean[:width])/std[:width]).clip(-3.5, 3.5)
    if np.any(parts[pair[:, 0]] != parts[pair[:, 1]]):
        raise ValueError('Pair crosses layout split')
    mapping = np.cumsum(train)-1
    ij = mapping[pair[train[pair[:, 0]]]]
    params, scales, sweep = [], [], {}
    for k, label in enumerate(HEADS):
        trials = [head(z[train], y[train,k], ij, lam, strength) for lam in PENALTIES]
        logits = np.array([z[valid]@t[:-1]+t[-1] for t in trials])
        losses = ((expit(logits)-y[valid,k])**2).mean(1)
        best = np.argmin(losses)
        sweep[label] = dict(val_brier=losses.tolist(), selected_penalty=PENALTIES[best])
        params.append(trials[best])
        scales.append(calibration(logits[best], y[valid,k]))
    pars = np.stack(params, 1)
    return dict(mean=mean, std=std, w=np.pad(pars[:-1], ((0,net.WIDTH-width),(0,0))),
                b=pars[-1], calibration=np.stack(scales, 1)), sweep


def evaluate(y, prob, pair):
    result = {}
    for k, label in enumerate(HEADS):
        a, b = pair.T
        keep = y[a,k] != y[b,k]
        margin = (prob[a,k]-prob[b,k])*(y[a,k]-y[b,k])
        key = margin[keep]
        result[label] = dict(**metrics(y[:,k], prob[:,k]), discordant=len(key),
                             preferred=int((key > 0.).sum()), tied=int((key == 0.).sum()))
    return result


def train(data):
    x, y, parts, groups = (data[k] for k in ('x','y','part','group'))
    pair = pairs(data)
    for group in np.unique(groups):
        if len(np.unique(parts[groups == group])) != 1:
            raise ValueError('Mixed layout partitions')
    report = dict(features=net.NAMES, penalties=PENALTIES, pair_weight=PAIR_WEIGHT,
                  sweep={}, deployed='paired')
    probs, models = {}, {}
    for key, width, strength in [('distance',len(net.BASIC),0.), ('pointwise',net.WIDTH,0.),
                                 ('paired',net.WIDTH,PAIR_WEIGHT)]:
        models[key], report['sweep'][key] = fit(x,y,parts,pair,width,strength)
        probs[key] = net.probabilities(models[key],x)
    for k, part in enumerate(PARTS):
        ix = parts == k
        g, gid = np.unique(groups[ix], return_inverse=True)
        local = (np.cumsum(ix)-1)[pair[ix[pair[:, 0]]]]
        scores = {name:evaluate(y[ix], p[ix], local) for name,p in probs.items()}
        report[part] = dict(layouts=len(g), pairs=len(local), **scores)
        if part == 'test':
            sample = np.random.default_rng(SEED).integers(len(g),size=(5000,len(g)))
            gains = {}
            for base in ('distance','pointwise'):
                d = (probs[base][ix]-y[ix])**2-(probs['paired'][ix]-y[ix])**2
                gains[base] = {}
                for h,label in enumerate(HEADS):
                    boot = (np.bincount(gid,weights=d[:,h])[sample].sum(1)
                            /np.bincount(gid)[sample].sum(1))
                    gains[base][label] = dict(mean=float(d[:,h].mean()),
                                              ci95=np.percentile(boot,[2.5,97.5]).tolist())
            report[part]['paired_brier_reduction'] = gains
    return models['paired'], report


def audit(dst, publish=False):
    files = [dst/f for f in ('weights.npz','records.json','samples.npz','scores.json')]
    if publish and any(f.exists() for f in files):
        raise FileExistsError('Choose an unused training destination')
    data, index = collect()
    model, report = train(data)
    if publish:
        save(files[1], index)
        np.savez_compressed(files[2], **data)
        np.savez_compressed(files[0], **model)
        save(files[3], report)
    else:
        compare(index, read(files[1]), 'index')
        compare(report, read(files[3]), 'scores')
        for file, expected in ((files[0],model),(files[2],data)):
            with np.load(file, allow_pickle=False) as z:
                if set(z.files) != expected.keys():
                    raise ValueError('Unexpected replay fields')
                for key,value in expected.items():
                    np.testing.assert_allclose(z[key],value,rtol=1.e-5,atol=1.e-7)
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('dst', type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(audit(args.dst,args.publish)['test'])
