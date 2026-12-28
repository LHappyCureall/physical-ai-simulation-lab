"""V111 sensor, angular trajectory, yaw correction, and calibrated tail prediction."""
from argparse import ArgumentParser
from itertools import product

import numpy as np
import torch

from anchor_lab.spin_fit import INPUTS,calibration,classify,errors,ridge,robust
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import spin
from .spin_windows import DIR,masks


SEED = 111042
WIDTH = 80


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
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    ok = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None] & ok for k,v in masks(data).items()}
    o = spin.observe(*(data[k] for k in spin.PAST),data['props'])
    return s,o,data,groups


def heads(s,o,data,mask):
    # Each completed stroke is a sensor label once, as the last stroke of a prefix.
    use = mask[:,0]
    i = np.flatnonzero(use)
    j = data['completed'][i]-1
    x,y = o['x'][i,j],data['previous'][i,j]
    net = dict(sensor=ridge(x,y,np.ones(len(i)),12.))
    state = spin.estimate(net,o)
    rng = np.random.default_rng(SEED)
    n = s['odd'].shape[-1]+state['odd'].shape[-1]+15
    p = s['even'].shape[-1]+state['even'].shape[-1]+state['odd'].shape[-1]
    net.update(signed=rng.normal(size=(n,WIDTH))*.16,shared=rng.normal(size=(p,WIDTH))*.14)
    features = spin.basis(net,s,state)
    raw = features['odd'][mask]
    profile = data['profile'][mask]
    net['profile'] = ridge(raw,profile,np.ones(len(raw)),85.)
    z = spin.profile(net,s,features)
    err = spin.wrap(spin.yaw(s['actual'])-s['nominal'])
    step = spin.wrap(err-spin.prior.lag(err))
    basis = z['reg'][mask]
    net['direct'] = robust(basis,err[mask],1.+.75*(abs(err[mask])>.52),130.)
    net['change'] = robust(basis,step[mask],1.+.75*(abs(step[mask])>.52),130.)
    return net,spin.alternatives(net,s,z)


def select(net,s,terms,tune):
    grid = np.asarray(list(product((0.,.25,.5,1.,1.5),(0.,.25,.5,1.,1.5),(0.,-.25,-.1,.1,.25,.5))))
    scores,choices = [],[]
    for k in range(4):
        use = tune[:,k]
        da = np.clip(terms[use,k]@grid.T,-.75,.75)
        truth = np.broadcast_to(s['actual'][use,k,None,:],(*da.shape,4))
        y = errors(s['nominal'][use,k,None]+da,truth)
        loss = y.mean(0)+.8*np.maximum(y-spin.TAIL,0.).mean(0)+.05*np.percentile(y,95,axis=0)
        i = int(loss.argmin())
        scores.append(loss.tolist())
        choices.append(dict(gain=grid[i].tolist(),score=float(loss[i]),v106=float(loss[0])))
    net['gain'] = np.asarray([q['gain'] for q in choices])
    return dict(choice=choices,grid=grid.tolist(),scores_by_horizon=scores)


def adjust(raw,y,tune):
    """Shrink the fitted log-odds calibration towards slope one, intercept zero."""
    x = np.stack((raw,np.ones_like(raw)),-1)
    pars = []
    for k in range(4):
        a,b = x[tune[:,k],k],y[tune[:,k],k]
        p = np.array([1.,0.])
        penalty = np.diag([4.,1.])
        for _ in range(16):
            prob = spin.sigmoid(a@p)
            d = (a.T*(prob*(1.-prob)))@a+penalty
            step = np.linalg.solve(d,a.T@(prob-b)+penalty@(p-[1.,0.]))
            p -= step/max(1.,np.max(abs(step)))
            p[0] = np.clip(p[0],.05,2.)
        pars.append(p)
    return np.asarray(pars).T


def train(publish=False):
    dst,log = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError(dst)
    s,o,data,groups = records()
    fit,tune,calib = groups.values()
    net,terms = heads(s,o,data,fit)
    result = select(net,s,terms,tune)
    print(result['choice'],flush=True)
    z = spin.predict(net,s,o,training=True)
    err = errors(s['nominal'],s['actual'],z['shift'])
    ref = errors(s['nominal'],s['actual'])
    tail = (err>spin.TAIL).astype(float)
    x = z['risk']
    net['classify'] = classify(x[fit],tail[fit])
    net['scale'] = ridge(x[fit],np.log1p(err[fit]),np.ones(int(fit.sum())),70.)
    net['temperature'],net['offset'] = adjust(x@net['classify'],tail,tune)
    scale = np.exp(np.clip(x@net['scale'],0.,4.))
    calibration_rows = calibration({k:s[k][calib] for k in ('layout','horizon')},err[calib]/scale[calib])
    net['quantile'] = np.array([r['quantile'] for r in calibration_rows])
    z = spin.predict(net,s,o)
    def rmse(x):
        return float(np.sqrt(np.mean(x**2)))
    def score(mask):
        rows = []
        for k in range(4):
            sel = mask & (s['horizon']==k)
            old,new = ref[sel],err[sel]
            p,radius = z['prob'][sel],z['radius'][sel]
            difference = z['curve'][sel]-data['profile'][sel]
            rows.append(dict(windows=len(new),v106_deg=float(old.mean()),v111_deg=float(new.mean()),
                v106_p95=float(np.percentile(old,95)),v111_p95=float(np.percentile(new,95)),
                v106_tail=int((old>spin.TAIL).sum()),v111_tail=int((new>spin.TAIL).sum()),
                radius_deg=float(radius.mean()),coverage=float((new<=radius).mean()),
                brier=rmse(p-tail[sel])**2,expected_tail=float(p.sum()),
                peak_rmse=rmse(difference[:,4]),profile_rmse=rmse(difference),
                reference_peak_rmse=rmse(s['reference_peak'][sel]-data['profile'][sel,4])))
        return rows
    def sensor(mask):
        i = np.flatnonzero(mask[:,0])
        j = data['completed'][i]-1
        a,b = data['previous'][i,j],z['observed'][i,j]
        return dict(strokes=len(i),rmse=rmse(b-a),zero_rmse=rmse(a))
    result.update(scores={k:score(v) for k,v in groups.items()},calibration=calibration_rows,
                  sensor={k:sensor(v) for k,v in groups.items()},
                  parent=digest(spin.PARENT),inputs=digest(DIR/'windows.npz'),seed=SEED,
                  tail_threshold_deg=spin.TAIL,alpha=spin.ALPHA,
                  temperature=net['temperature'].tolist(),offset=net['offset'].tolist())
    print(result['scores']['calibration'][-1],result['sensor'])
    if publish:
        np.savez_compressed(dst,**net,parent=result['parent'])
        save(log,dict(**result,weights=digest(dst)))
    else:
        with np.load(dst,allow_pickle=False) as z:
            if str(z['parent'])!=result['parent']:
                raise ValueError('V106 parent mismatch')
            for k,v in net.items():
                np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
        compare(dict(**result,weights=digest(dst)),read(log),'V111 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
