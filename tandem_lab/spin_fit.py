"""Fit V98 on recorded angular impulses, tune yaw, then calibrate on V96 only."""
from argparse import ArgumentParser

import numpy as np
import torch

from lateral_lab.spin_fit import INPUTS,calibration,classify,errors as angular_error,ridge
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import spin
from .spin_windows import masks,DIR


def errors(angle,actual,delta=0.):
    corrected = angle+delta
    return angular_error(corrected.ravel(),actual.reshape(-1,4)).reshape(angle.shape)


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


def choose(z,s,fit,tune):
    err = spin.wrap(spin.yaw(s['actual'])-s['nominal'])
    x,y = z['x'][fit],err[fit]
    coef = np.zeros(x.shape[-1])
    for _ in range(10):
        w = (1.+(np.abs(y)>.52))/np.sqrt(1.+((x@coef-y)/.14)**2)
        coef = ridge(x,y,w,120.)
    grid = []
    for gain in (0.,.15,.3,.6,1.):
        for carry in (0.,.05,.10,.20,-.05,-.1,-.2):
            da = spin.correction(dict(yaw=gain*coef,carry=carry),z)
            y = errors(s['nominal'],s['actual'],da)
            scores = []
            for i in range(4):
                r = y[tune[:,i],i]
                scores.append(float(r.mean()+.8*np.maximum(r-spin.TAIL,0.).mean()+.05*np.percentile(r,95)))
            grid.append(dict(gain=gain,carry=carry,score=float(np.mean(scores)),horizons=scores))
    choice = min(grid,key=lambda r:r['score'])
    return dict(yaw=coef*choice['gain'],carry=np.array(choice['carry'])),dict(choice=choice,grid=grid)


def train(publish=False):
    dst,log = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError(dst)
    s,groups = records()
    a,b,c = groups.values()
    y = s['measured'][a]-s['phase'][a]
    x = s['x'][a]
    net = dict(impulse=ridge(x,y,np.ones(len(y)),90.))
    z = spin.transfer(net,s)
    params,result = choose(z,s,a,b)
    net.update(params)
    print(result['choice'],flush=True)
    err = errors(s['nominal'],s['actual'],spin.correction(net,z))
    tail = (err>spin.TAIL).astype(float)
    features = z['risk']
    net['classify'] = classify(features[a],tail[a])
    net['scale'] = ridge(features[a],np.log1p(err[a]),np.ones(int(a.sum())),55.)
    logits = features@net['classify']
    # Tune a regularized log-odds intercept per horizon. Keep V96 for interval calibration.
    offset = np.zeros(4)
    for _ in range(12):
        p = 1./(1.+np.exp(-np.clip(logits+offset,-20.,20.)))
        offset -= (((p-tail)*b).sum(0)+2.*offset)/((p*(1.-p)*b).sum(0)+2.)
    net['offset'] = offset
    scale = np.exp(np.clip(features@net['scale'],0.,4.))
    calib = calibration({k:s[k][c] for k in ('layout','horizon')},err[c]/scale[c])
    net['quantile'] = np.array([r['quantile'] for r in calib])
    da,radius,prob = spin.predict(net,s)
    ref = errors(s['nominal'],s['actual'])
    pred = np.concatenate((z['peak'][...,None],z['inc'].reshape(*s['phase'].shape[:2],9)),axis=-1)*1000.
    def score(mask):
        rows = []
        for j in range(4):
            sel = mask & (s['horizon']==j)
            old,new = ref[sel],err[sel]
            p = prob[sel]
            def impulse_rmse(q):
                return float(np.sqrt(np.mean((q[sel]-s['measured'][sel])**2)))
            rows.append(dict(windows=len(old),v95_deg=float(old.mean()),v98_deg=float(new.mean()),
                             v95_p95=float(np.percentile(old,95)),v98_p95=float(np.percentile(new,95)),
                             v95_impulse_rmse=impulse_rmse(s['phase']),v98_impulse_rmse=impulse_rmse(pred),
                             v95_tail=int((old>spin.TAIL).sum()),v98_tail=int((new>spin.TAIL).sum()),
                             radius_deg=float(radius[sel].mean()),coverage=float((new<=radius[sel]).mean()),
                             brier=float(np.mean((p-tail[sel])**2)),expected_tail=float(p.sum())))
        return rows
    result.update(scores={k:score(v) for k,v in groups.items()},calibration=calib,
                  parent=digest(spin.PARENT),inputs=digest(DIR/'windows.npz'),
                  tail_threshold_deg=spin.TAIL,alpha=spin.ALPHA,offset=offset.tolist())
    print(result['scores']['calibration'][-1])
    if publish:
        np.savez_compressed(dst,**net,parent=result['parent'])
        save(log,dict(**result,weights=digest(dst)))
    else:
        with np.load(dst,allow_pickle=False) as z:
            if str(z['parent'])!=result['parent']:
                raise ValueError('V95 parent mismatch')
            for k,v in net.items():
                np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
        compare(dict(**result,weights=digest(dst)),read(log),'V98 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
