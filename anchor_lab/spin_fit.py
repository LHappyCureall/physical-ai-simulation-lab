"""Fit V106 temporal contact cues and angular transfer, then calibrate on V104."""
from argparse import ArgumentParser

import numpy as np
import torch

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from tandem_lab.spin_fit import INPUTS,calibration,classify,errors,ridge
from . import spin
from .spin_windows import DIR,masks


SEED = 106096
HIDDEN = 96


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
    s['timing'] = data['timing']
    s['actual'] = data['actual'][:,:,0,3:]
    s['measured'] = np.concatenate((data['momentum'][...,2:3],
                                   data['balance'].reshape(*s['nominal'].shape,9)),axis=-1)*1000.
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    ok = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None] & ok for k,v in masks(data).items()}
    return s,groups


def robust(x,y,w,penalty=125.):
    coef = np.zeros(x.shape[-1])
    for _ in range(12):
        weight = w/np.sqrt(1.+((x@coef-y)/.15)**2)
        coef = ridge(x,y,weight,penalty)
    return coef


def train_heads(s,mask):
    rng = np.random.default_rng(SEED)
    net = dict(signed=rng.normal(size=(s['odd'].shape[-1],HIDDEN))*.24,
               shared=rng.normal(size=(s['even'].shape[-1],HIDDEN))*.18)
    # Learn contact existence, pre-existing contact and conditional forward phase.
    x,y = s['even']@net['shared'],s['odd']@net['signed']
    shared = np.concatenate((s['even'],abs(s['odd']),.5*(np.tanh(x+y)+np.tanh(x-y))),axis=-1)
    hit = s['timing'][...,0]>0.
    onset = s['timing'][...,1]
    net['contact'] = classify(shared[mask],hit[mask].astype(float))
    net['preload'] = classify(shared[mask&hit],(onset[mask&hit]<=0.).astype(float))
    use = mask&hit&(onset>0.)
    net['clock'] = ridge(shared[use],onset[use]-.65,np.ones(use.sum()),32.)
    e = spin.events(net,s)
    a = e['raw'][mask]
    y = (s['measured']-s['phase'])[mask,1:]
    net['transfer'] = ridge(a,y,np.ones(len(a)),110.)
    turns = s['timing'][...,3:]/s['inertia'][...,None]
    net['bins'] = ridge(a,turns[mask],np.ones(len(a)),100.)
    z = spin.transfer(net,s,e)
    error = spin.wrap(spin.yaw(s['actual'])-s['nominal'])
    changes = spin.wrap(error-spin.lag(error))
    basis = z['design'][mask]
    net['endpoint'] = robust(basis,error[mask],1.+.75*(abs(error[mask])>.52))
    net['increment'] = robust(basis,changes[mask],1.+.5*(abs(changes[mask])>.52))
    return net


def select(net,s,tune):
    """Tune bounded mixing on a separate group, excluding interval calibration."""
    from itertools import product
    e = spin.events(net,s)
    z = spin.transfer(net,s,e)
    r = spin.residual(net,s,e,z)
    terms = spin.alternatives(s,z,r)
    gains = list(product((0.,.25,.5,1.),(0.,.25,.5,1.),(0.,-.25,.25,.5),(0.,-.10,.10,.25)))
    grid = np.array(gains)
    selected,scores = [],[]
    for j in range(4):
        use = tune[:,j]
        correction = np.clip(terms[use,j]@grid.T,-.32,.32)
        truth = np.broadcast_to(s['actual'][use,j,None,:],(*correction.shape,4))
        y = errors(s['nominal'][use,j,None]+correction,truth)
        score = y.mean(0)+.8*np.maximum(y-spin.TAIL,0.).mean(0)+.05*np.percentile(y,95,axis=0)
        best = int(score.argmin())
        selected.append(dict(gain=list(gains[best]),score=float(score[best]),v102=float(score[0])))
        scores.append(score)
    net['gain'] = np.array([q['gain'] for q in selected])
    common = np.mean(scores,0)
    return dict(choice=selected,common=list(gains[common.argmin()]),grid=grid.tolist(),scores_by_horizon=np.array(scores).tolist())


def train(publish=False):
    dst,log = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError(dst)
    s,groups = records()
    fit,tune,calibration_rows = groups.values()
    net = train_heads(s,fit)
    result = select(net,s,tune)
    print(result['choice'],flush=True)
    z = spin.predict(net,s,training=True)
    err = errors(s['nominal'],s['actual'],z['shift'])
    ref = errors(s['nominal'],s['actual'])
    tail = (err>spin.TAIL).astype(float)
    features = z['risk']
    net['classify'] = classify(features[fit],tail[fit])
    net['scale'] = ridge(features[fit],np.log1p(err[fit]),np.ones(int(fit.sum())),55.)
    logits = features@net['classify']
    offset = np.zeros(4)
    for _ in range(12):
        p = spin.sigmoid(logits+offset)
        offset -= (((p-tail)*tune).sum(0)+2.*offset)/((p*(1.-p)*tune).sum(0)+2.)
    net['offset'] = offset
    scale = np.exp(np.clip(features@net['scale'],0.,4.))
    c = calibration_rows
    calib = calibration({k:s[k][c] for k in ('layout','horizon')},err[c]/scale[c])
    net['quantile'] = np.array([r['quantile'] for r in calib])
    z = spin.predict(net,s)
    def score(mask):
        rows = []
        for j in range(4):
            sel = mask & (s['horizon']==j)
            old,new = ref[sel],err[sel]
            p,radius = z['prob'][sel],z['radius'][sel]
            contact = s['timing'][sel,0]
            hit = sel & (s['timing'][...,0]>0.) & (s['timing'][...,1]>0.)
            ms = s['timing'][hit,2]*1000.
            y = s['timing'][hit,1]
            def rmse(arr):
                return float(np.sqrt(np.mean(arr**2)))
            recorded = s['measured'][sel,1:]
            rows.append(dict(windows=len(new),v102_deg=float(old.mean()),v106_deg=float(new.mean()),
                v102_p95=float(np.percentile(old,95)),v106_p95=float(np.percentile(new,95)),
                v102_tail=int((old>spin.TAIL).sum()),v106_tail=int((new>spin.TAIL).sum()),
                radius_deg=float(radius.mean()),coverage=float((new<=radius).mean()),
                brier=float(np.mean((p-tail[sel])**2)),expected_tail=float(p.sum()),
                contact_brier=rmse(z['hit'][sel]-contact)**2,onsets=len(y),
                onset_mae_ms=float(np.mean(ms*abs(z['onset'][hit]-y))),
                geometry_mae_ms=float(np.mean(ms*abs(s['geometry'][hit]-y))),
                v98_impulse=rmse(recorded-s['phase'][sel,1:]),
                v106_impulse=rmse(recorded-z['inc'][sel].reshape(-1,9)*1000.)))
        return rows
    result.update(scores={k:score(v) for k,v in groups.items()},calibration=calib,
                  parent=digest(spin.PARENT),inputs=digest(DIR/'windows.npz'),seed=SEED,
                  tail_threshold_deg=spin.TAIL,alpha=spin.ALPHA,offset=offset.tolist())
    print(result['scores']['calibration'][-1])
    if publish:
        np.savez_compressed(dst,**net,parent=result['parent'])
        save(log,dict(**result,weights=digest(dst)))
    else:
        with np.load(dst,allow_pickle=False) as z:
            if str(z['parent'])!=result['parent']:
                raise ValueError('V102 parent mismatch')
            for k,v in net.items():
                np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
        compare(dict(**result,weights=digest(dst)),read(log),'V106 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
