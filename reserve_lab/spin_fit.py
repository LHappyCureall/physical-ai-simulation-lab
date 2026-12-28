"""V115. Replay large errors, learn spin modes, tune on V100–108 and calibrate on V112."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from rescue_lab.spin_fit import INPUTS,calibration,classify,errors,ridge,robust,adjust,select
from . import spin
from .spin_windows import DIR,masks


def records():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'windows.npz')!=read(DIR/'windows.json')['windows']:
        raise ValueError('Changed training archive')
    with np.load(DIR/'windows.npz',allow_pickle=False) as z:
        data = dict(z)
    parent = spin.prior.load()
    chunks = [spin.signals(parent['prior'],*(data[k][i:i+256] for k in INPUTS))
              for i in range(0,len(data['h']),256)]
    s = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    s['actual'] = data['actual'][:,:,0,3:]
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    ok = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None] & ok for k,v in masks(data).items()}
    o = spin.observe(*(data[k] for k in spin.PAST),data['props'])
    return s,o,data,groups


def heads(x,target,w):
    """Canonicalize active samples by sign, with a separate near-zero expert."""
    resolved = abs(target[:,4])>spin.MIN_SPIN
    sign = np.sign(target[resolved,4])
    a,b = x['odd'][resolved],x['even'][resolved]
    features = np.column_stack((a*sign[:,None],b))
    y = target[resolved]*sign[:,None]
    def expert(x,y,w):
        curve = ridge(x,y[:,:9],w,85.)
        angles = [robust(x,y[:,j],w,125.) for j in (9,10)]
        return np.column_stack((curve,*angles))
    coef = expert(features,y,w[resolved])
    still = expert(x['odd'][~resolved],target[~resolved],w[~resolved])
    # The active and sign scores use the same empirical replay multiplicities.
    repeats = np.repeat(np.arange(len(resolved)),w)
    pos = np.repeat(np.arange(len(a)),w[resolved])
    sign_x = np.column_stack((np.ones(len(pos)),a[pos]))
    # Use the ordinary classifier with a mirrored sample and a cancelled intercept.
    both = np.vstack((sign_x,sign_x*np.r_[1.,-np.ones(a.shape[-1])]))
    label = np.r_[sign[pos]>0.,sign[pos]<0.]
    return dict(orientation=coef[:a.shape[1]],strength=coef[a.shape[1]:],still=still,
                sign=classify(both,label)[1:],
                active=classify(x['even'][repeats],resolved[repeats].astype(float)))


def calibrate_gate(net,x,peak,tune):
    active = abs(peak)>spin.MIN_SPIN
    net['active_temp'],net['active_bias'] = adjust(x['even']@net['active'],active,tune)
    score = x['odd']@net['sign']
    # Reflect the sign labels to keep the odds antisymmetric (zero intercept).
    mirror = lambda x: np.concatenate((x,x),0)
    net['sign_temp'],_ = adjust(np.concatenate((score,-score),0),
                               np.concatenate((peak>0.,peak<0.),0),mirror(active&tune))


def fit(s,o,data,groups,parent,z,replay):
    train,tune,calib = groups.values()
    nominal = s['nominal']+z['shift']
    old = errors(nominal,s['actual'])
    err = spin.wrap(spin.yaw(s['actual'])-nominal)
    inc = spin.wrap(err-spin.lag(err))
    x = spin.features(s,z)
    target = np.concatenate((data['profile'],err[...,None],inc[...,None]),-1)
    weights = np.ones_like(old,dtype=int)
    if replay:
        # Replay each >30 degree endpoint twice more and each >60 four times more.
        weights += 2*(old>spin.TAIL)+2*(old>2.*spin.TAIL)
    net = heads({k:v[train] for k,v in x.items()},target[train],weights[train])
    calibrate_gate(net,x,target[...,4],tune)
    branch = spin.profiles(net,x)
    _,terms = spin.candidates(s,x,branch)
    result = select(net,dict(s,nominal=nominal),terms,tune)
    for row in result['choice']:
        row['v111'] = row.pop('v106')
    model = dict(net,prior=parent)
    p = spin.predict(model,s,o,training=True,parent=z)
    y = errors(s['nominal'],s['actual'],p['shift'])
    tail = (y>spin.TAIL).astype(float)
    risk = p['risk']
    # Fit the warning heads on the original population to avoid prevalence bias.
    net['classify'] = classify(risk[train],tail[train])
    net['scale'] = ridge(risk[train],np.log1p(y[train]),np.ones(int(train.sum())),70.)
    net['temperature'],net['offset'] = adjust(risk@net['classify'],tail,tune)
    scale = np.exp(np.clip(risk@net['scale'],0.,4.))
    rows = calibration({k:s[k][calib] for k in ('layout','horizon')},y[calib]/scale[calib])
    net['quantile'] = np.array([r['quantile'] for r in rows])
    p = spin.predict(dict(net,prior=parent),s,o,parent=z)
    def score(mask):
        rows = []
        for k in range(4):
            sel = mask & (s['horizon']==k)
            baseline,new = old[sel],y[sel]
            prob,radius = p['prob'][sel],p['radius'][sel]
            peak = target[sel,4]
            active = abs(peak)>spin.MIN_SPIN
            sign = peak[active]>0.
            positive = p['positive'][sel][active]
            rows.append(dict(windows=len(new),v111_deg=float(baseline.mean()),v115_deg=float(new.mean()),
                v111_p95=float(np.percentile(baseline,95)),v115_p95=float(np.percentile(new,95)),
                v111_tail=int((baseline>spin.TAIL).sum()),v115_tail=int((new>spin.TAIL).sum()),
                radius_deg=float(radius.mean()),coverage=float((new<=radius).mean()),
                brier=float(np.mean((prob-tail[sel])**2)),expected_tail=float(prob.sum()),
                active_brier=float(np.mean((p['active'][sel]-active)**2)),
                sign_brier=float(np.mean((positive-sign)**2)),resolved=int(active.sum()),
                sign_hits=int(((positive>=.5)==sign).sum()),
                peak_rmse=float(np.sqrt(np.mean((p['curve'][sel,4]-peak)**2))),
                prior_peak_rmse=float(np.sqrt(np.mean((z['curve'][sel,4]-peak)**2)))))
        return rows
    result.update(scores={k:score(v) for k,v in groups.items()},calibration=rows,
                  parent=digest(spin.PARENT),inputs=digest(DIR/'windows.npz'),
                  tail_threshold_deg=spin.TAIL,alpha=spin.ALPHA,
                  replay=dict(enabled=replay,unique=int(train.sum()),with_repeats=int(weights[train].sum()),
                              over_30=int((old[train]>spin.TAIL).sum()),
                              over_60=int((old[train]>2.*spin.TAIL).sum())),
                  gate={k:net[k].tolist() for k in ('active_temp','active_bias','sign_temp')})
    return net,result


def train(publish=False):
    files = [('weights.npz','fit.json',True),('uniform.npz','uniform.json',False)]
    if publish and any((DIR/path).exists() for pair in files for path in pair[:2]):
        raise FileExistsError('V115 model files already exist')
    s,o,data,groups = records()
    parent = spin.prior.load()
    z = spin.prior.predict(parent,s,o)
    for path,meta,replay in files:
        dst,log = DIR/path,DIR/meta
        net,result = fit(s,o,data,groups,parent,z,replay)
        print(result['replay'],result['choice'],result['scores']['calibration'][-1],flush=True)
        if publish:
            np.savez_compressed(dst,**net,parent=result['parent'])
            save(log,dict(**result,weights=digest(dst)))
        else:
            with np.load(dst,allow_pickle=False) as zc:
                if str(zc['parent'])!=result['parent']:
                    raise ValueError('V111 parent mismatch')
                for k,v in net.items():
                    np.testing.assert_allclose(v,zc[k],atol=1.e-7,rtol=0.)
            compare(dict(**result,weights=digest(dst)),read(log),'V115 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
