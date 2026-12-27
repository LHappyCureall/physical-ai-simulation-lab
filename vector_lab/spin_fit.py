"""Fit V102 sign probabilities and paired momentum profiles, then calibrate on V100."""
from argparse import ArgumentParser

import numpy as np
import torch

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from tandem_lab.spin_fit import INPUTS,calibration,classify,errors,ridge
from . import spin
from .spin_windows import DIR,masks


SEED = 102048
HIDDEN = 48


def records():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'windows.npz')!=read(DIR/'windows.json')['windows']:
        raise ValueError('Changed training archive')
    with np.load(DIR/'windows.npz',allow_pickle=False) as z:
        data = dict(z)
    parent = spin.prior.load()
    chunks = [spin.signals(parent,*(data[k][i:i+256] for k in INPUTS))
              for i in range(0,len(data['h']),256)]
    s = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    s['actual'] = data['actual'][:,:,0,3:]
    s['measured'] = np.concatenate((data['momentum'][...,2:3],
                                   data['balance'].reshape(*s['nominal'].shape,9)),axis=-1)*1000.
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    ok = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None] & ok for k,v in masks(data).items()}
    return s,groups


def train_heads(s,fit,tune):
    rng = np.random.default_rng(SEED)
    net = dict(signed=rng.normal(size=(s['odd'].shape[-1],HIDDEN))*.20,
               shared=rng.normal(size=(s['even'].shape[-1],HIDDEN))*.15)
    sign,branches = spin.features(net,s)
    peak = s['measured'][...,0]
    active = abs(peak)>=spin.MIN_SPIN
    rows = fit & active
    x,y = sign[rows],(peak[rows]>0.).astype(float)
    # Mirror augmentation leaves no preferred spin direction or free sign intercept.
    paired = np.concatenate((x,-x))
    features = np.column_stack((np.ones(len(paired)),paired))
    net['sign'] = classify(features,np.r_[y,1.-y])[1:]
    tune_rows = tune & active
    logits = sign[tune_rows]@net['sign']
    label = peak[tune_rows]>0.
    temperatures = []
    for t in np.arange(.4,1.61,.1):
        p = spin.sigmoid(t*logits)
        temperatures.append(dict(inverse=float(t),brier=float(np.mean((p-label)**2))))
    net['temperature'] = np.array(min(temperatures,key=lambda r:r['brier'])['inverse'])
    # Known sign picks a branch during fitting only. Inference evaluates both.
    negative = peak[fit]<0.
    x = branches[fit][np.arange(len(negative)),negative.astype(int)]
    yaw = spin.wrap(spin.yaw(s['actual'])-s['nominal'])
    targets = np.column_stack((s['measured'][fit],yaw[fit]))*np.where(negative[:,None],-1.,1.)
    net['profiles'] = ridge(x,targets,np.ones(len(x)),85.)
    # Robust yaw fit suppresses isolated pose outliers, without changing the physical targets.
    coef = net['profiles'][:,-1]
    for _ in range(10):
        w = 1./np.sqrt(1.+((x@coef-targets[:,-1])/.18)**2)
        coef = ridge(x,targets[:,-1],w,85.)
    net['profiles'][:,-1] = coef
    return net,dict(temperatures=temperatures,fit_resolved=int(rows.sum()),
                    tune_resolved=int(tune_rows.sum()),inverse_temperature=float(net['temperature']))


def select(net,s,tune):
    h = spin.hypotheses(net,s)
    grid = []
    for mix in (0.,.125,.25,.5,.75,1.):
        _,mean,_ = spin.angles(h,mix)
        for gain in (0.,.125,.25,.5,.75,1.):
            y = errors(s['nominal'],s['actual'],np.clip(mean*gain,-.32,.32))
            scores = []
            for j in range(4):
                r = y[tune[:,j],j]
                scores.append(float(r.mean()+.8*np.maximum(r-spin.TAIL,0.).mean()+.05*np.percentile(r,95)))
            grid.append(dict(mix=mix,gain=gain,score=float(np.mean(scores)),horizons=scores))
    # A mean over horizons can hide conflicting contact and free-motion errors.
    # Choose separately at each horizon, retaining the zero-gain option.
    choice = []
    for j in range(4):
        selected = min(grid,key=lambda r:r['horizons'][j])
        choice.append(dict(mix=selected['mix'],gain=selected['gain'],score=selected['horizons'][j]))
    net.update(mix=np.array([v['mix'] for v in choice]),gain=np.array([v['gain'] for v in choice]))
    return dict(choice=choice,common=min(grid,key=lambda r:r['score']),grid=grid)


def train(publish=False):
    dst,log = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError(dst)
    s,groups = records()
    a,b,c = groups.values()
    net,result = train_heads(s,a,b)
    result.update(select(net,s,b))
    print(result['choice'],flush=True)
    z = spin.predict(net,s)
    err = errors(s['nominal'],s['actual'],z['shift'])
    ref = errors(s['nominal'],s['actual'])
    tail = (err>spin.TAIL).astype(float)
    features = z['risk']
    net['classify'] = classify(features[a],tail[a])
    net['scale'] = ridge(features[a],np.log1p(err[a]),np.ones(int(a.sum())),55.)
    logits = features@net['classify']
    offset = np.zeros(4)
    for _ in range(12):
        p = spin.sigmoid(logits+offset)
        offset -= (((p-tail)*b).sum(0)+2.*offset)/((p*(1.-p)*b).sum(0)+2.)
    net['offset'] = offset
    scale = np.exp(np.clip(features@net['scale'],0.,4.))
    calib = calibration({k:s[k][c] for k in ('layout','horizon')},err[c]/scale[c])
    net['quantile'] = np.array([r['quantile'] for r in calib])
    radius,prob = spin.intervals(net,z)
    measured = s['measured'][...,0]
    def score(mask):
        rows = []
        for j in range(4):
            sel = mask & (s['horizon']==j)
            old,new = ref[sel],err[sel]
            p = prob[sel]
            active = sel & (abs(measured)>=spin.MIN_SPIN)
            positive = measured[active]>0.
            sign = z['weights'][...,0][active]
            rows.append(dict(windows=len(new),resolved=int(active.sum()),positive=int(positive.sum()),
                             v98_wrong=int(np.sum((s['phase'][...,0][active]>0.)!=positive)),
                             v102_wrong=int(np.sum((sign>=.5)!=positive)),
                             sign_brier=float(np.mean((sign-positive)**2)),
                             v98_deg=float(old.mean()),v102_deg=float(new.mean()),
                             v98_p95=float(np.percentile(old,95)),v102_p95=float(np.percentile(new,95)),
                             v98_tail=int((old>spin.TAIL).sum()),v102_tail=int((new>spin.TAIL).sum()),
                             radius_deg=float(radius[sel].mean()),coverage=float((new<=radius[sel]).mean()),
                             brier=float(np.mean((p-tail[sel])**2)),expected_tail=float(p.sum())))
        return rows
    result.update(scores={k:score(v) for k,v in groups.items()},calibration=calib,
                  parent=digest(spin.PARENT),inputs=digest(DIR/'windows.npz'),seed=SEED,
                  min_spin=spin.MIN_SPIN,tail_threshold_deg=spin.TAIL,alpha=spin.ALPHA,offset=offset.tolist())
    print(result['scores']['calibration'][-1])
    if publish:
        np.savez_compressed(dst,**net,parent=result['parent'])
        save(log,dict(**result,weights=digest(dst)))
    else:
        with np.load(dst,allow_pickle=False) as z:
            if str(z['parent'])!=result['parent']:
                raise ValueError('V98 parent mismatch')
            for k,v in net.items():
                np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
        compare(dict(**result,weights=digest(dst)),read(log),'V102 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
