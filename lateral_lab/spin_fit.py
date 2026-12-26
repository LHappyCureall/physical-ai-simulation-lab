"""Fit V95 to executed V56–92 commands and calibrate its horizon-specific intervals."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import spin
from .spin_windows import masks,DIR


SEED = 95048
HIDDEN = 96
GAINS = (0.,.25,.5,.75,1.)
TAIL_WEIGHTS = (0.,.5,1.5)
INPUTS = ('obs','commands','guide','props','tiles','count')


def records():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'windows.npz')!=read(DIR/'windows.json')['windows']:
        raise ValueError('Changed training archive')
    with np.load(DIR/'windows.npz',allow_pickle=False) as z:
        data = dict(z)
    groups = masks(data)
    obs,u,guide,props,tiles,count = args = [data[k] for k in INPUTS]
    with torch.no_grad():
        weights = spin.prior.load()
        pred = torch.cat([weights(*(torch.as_tensor(v[j:j+256],dtype=torch.double) for v in args))
                          for j in range(0,len(u),256)]).numpy()
    paths = guide.copy()
    paths[:,:,0,:2] += pred[:,:,:2]
    paths[:,:,0,3:] = pred[:,:,2:6]
    odd,even = spin.features(*args,paths,pred[:,:,6])
    horizon = np.broadcast_to(np.arange(4),u.shape[:2])
    valid = horizon<data['h'][:,None]
    layout = np.broadcast_to(data['key'][:,None],valid.shape)
    out = {}
    for group,mask in groups.items():
        ok = valid & mask[:,None]
        out[group] = dict(odd=odd[ok],even=even[ok],layout=layout[ok],horizon=horizon[ok],
                          nominal=spin.yaw(paths[:,:,0])[ok],truth=data['actual'][:,:,0,3:][ok])
    return out


def initialize(data):
    rng = np.random.default_rng(SEED)
    odd,even = data['odd'],data['even']
    return dict(signed=rng.normal(size=(odd.shape[1],HIDDEN))*.35,
                shared=rng.normal(size=(odd.shape[1]+even.shape[1],HIDDEN))*.24,
                bias=rng.normal(size=HIDDEN)*.55)


def errors(nominal,truth,correction=0.):
    """Full SO(3) angular distance to target, with the planar heading corrected."""
    half = .5*(nominal+correction)
    d = np.sin(half)*truth[:,2]+np.cos(half)*truth[:,3]
    cosine = np.clip(abs(d)/np.linalg.norm(truth,axis=1),0.,1.)
    return np.degrees(2*np.arccos(cosine))


def quantile(scores,alpha=spin.ALPHA):
    """Split conformal order statistic. Infinite radius becomes the SO(3) diameter."""
    rank = int(np.ceil((len(scores)+1)*(1.-alpha)))
    if not len(scores) or rank>len(scores):
        return 180.
    return float(np.partition(scores,rank-1)[rank-1])


def calibration(data,ratio):
    # Max pooling gives one nonconformity score per layout and horizon even
    # when several overlapping windows contribute residuals at that horizon.
    rows = []
    for h in range(4):
        ok = data['horizon']==h
        keys,idx = np.unique(data['layout'][ok],return_inverse=True)
        maxima = np.zeros(len(keys))
        np.maximum.at(maxima,idx,ratio[ok])
        rows.append(dict(layouts=len(keys),quantile=quantile(maxima)))
    return rows


def ridge(x,y,w,penalty):
    xx = x.T*w
    return np.linalg.solve(xx@x+penalty*np.eye(x.shape[1]),xx@y)


def residual(x,data,tail):
    truth = np.degrees(spin.wrap(spin.yaw(data['truth'])-data['nominal']))
    h = data['horizon']
    balance = np.sqrt(len(h)/(4.*np.bincount(h)[h]))
    w = balance*(1.+tail*(abs(truth)>spin.TAIL))
    pred = np.zeros(len(h))
    log = []
    for step in range(12):
        weight = w/np.sqrt(1.+((pred-truth)/8.)**2)
        coef = ridge(x,truth,weight,25.)
        pred = x@coef
        log.append(float(np.average(np.sqrt(64.+(pred-truth)**2)-8.,weights=w)))
    return coef,log


def classify(x,y):
    """Regularized Bernoulli likelihood, with a separate unpenalized intercept."""
    penalty = np.diag([0.]+[60.]*(x.shape[1]-1))
    coef = np.zeros(x.shape[1])
    for _ in range(16):
        p = 1./(1.+np.exp(-np.clip(x@coef,-20.,20.)))
        curvature = x.T*(p*(1.-p))
        step = np.linalg.solve(curvature@x+penalty,x.T@(p-y)+penalty@coef)
        coef -= step
        if np.linalg.norm(step)<1.e-8:
            break
    return coef


def stats(data,net):
    shift,risk = spin.basis(net,data['odd'],data['even'])
    delta,radius,prob = spin.update(net,shift,risk,data['horizon'])
    baseline = errors(data['nominal'],data['truth'])
    corrected = errors(data['nominal'],data['truth'],delta)
    groups = []
    for h in range(4):
        ok = data['horizon']==h
        a,b,r,p = baseline[ok],corrected[ok],radius[ok],prob[ok]
        groups.append(dict(windows=len(a),prior_deg=float(a.mean()),v95_deg=float(b.mean()),
                           prior_p95=float(np.percentile(a,95)),v95_p95=float(np.percentile(b,95)),
                           prior_tail=int((a>spin.TAIL).sum()),v95_tail=int((b>spin.TAIL).sum()),
                           radius_deg=float(r.mean()),coverage=float((b<=r).mean()),
                           brier=float(np.mean((p-(b>spin.TAIL))**2)),expected_tail=float(p.sum())))
    return groups


def choose(net,fit,tune):
    shift,_ = spin.basis(net,fit['odd'],fit['even'])
    x,_ = spin.basis(net,tune['odd'],tune['even'])
    grid,coefficients,logs = [],{},{}
    for tail in TAIL_WEIGHTS:
        coef,log = residual(shift,fit,tail)
        coefficients[tail] = coef
        logs[str(tail)] = log
        correction = np.radians(np.clip(x@coef,-20.,20.))
        for gain in GAINS:
            cost = []
            err = errors(tune['nominal'],tune['truth'],correction*gain)
            for k in range(4):
                e = err[tune['horizon']==k]
                cost.append(float(e.mean()+.8*np.maximum(e-spin.TAIL,0.).mean()+.05*np.percentile(e,95)))
            grid.append(dict(model='residual',gain=gain,tail=tail,cost=float(np.mean(cost)),by_horizon=cost))
    # An alternative low-variance residual corrects cumulative turn while
    # damping the prior's yaw change. Keep the identity as a legal candidate.
    for turn in (0.,.025,.05,.10):
        for damp in (0.,.10,.25,.50):
            slope = np.zeros(x.shape[1])
            slope[1],slope[2] = np.degrees([turn/2.,-damp/5.])
            correction = np.radians(np.clip(x@slope,-20.,20.))
            err = errors(tune['nominal'],tune['truth'],correction)
            cost = []
            for k in range(4):
                e = err[tune['horizon']==k]
                cost.append(float(e.mean()+.8*np.maximum(e-spin.TAIL,0.).mean()+.05*np.percentile(e,95)))
            grid.append(dict(model='turn',turn=turn,damp=damp,gain=1.,cost=float(np.mean(cost)),by_horizon=cost))
            coefficients[turn,damp] = slope
    best = min(grid,key=lambda r:r['cost'])
    key = best['tail'] if best['model']=='residual' else (best['turn'],best['damp'])
    net.update(regression=coefficients[key],gain=np.array(best['gain']))
    return dict(selected=best,grid=grid,logs=logs)


def train(publish=False):
    dst,log = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError(dst)
    groups = records()
    net = initialize(groups['fit'])
    results = choose(net,groups['fit'],groups['tune'])
    print(results['selected'],flush=True)
    for name in ('fit','calibration'):
        data = groups[name]
        shift,risk = spin.basis(net,data['odd'],data['even'])
        delta = np.radians(np.clip(shift@net['regression'],-20.,20.)*net['gain'])
        err = errors(data['nominal'],data['truth'],delta)
        if name=='fit':
            net['log_scale'] = ridge(risk,np.log1p(err),np.ones_like(err),40.)
            net['classifier'] = classify(risk,(err>spin.TAIL).astype(float))
        else:
            scale = np.exp(np.clip(risk@net['log_scale'],0.,4.))
            rows = calibration(data,err/scale)
            net['quantile'] = np.array([r['quantile'] for r in rows])
            results['calibration'] = rows
    results.update(scores={k:stats(v,net) for k,v in groups.items()},seed=SEED,
                   parent=digest(spin.PARENT),inputs=digest(DIR/'windows.npz'),
                   tail_threshold_deg=spin.TAIL,alpha=spin.ALPHA)
    print(results['scores']['calibration'][-1],flush=True)
    if publish:
        np.savez_compressed(dst,**net,parent=results['parent'])
        save(log,dict(**results,weights=digest(dst)))
    else:
        with np.load(dst,allow_pickle=False) as z:
            if str(z['parent'])!=results['parent']:
                raise ValueError('V90 parent mismatch')
            for k,v in net.items():
                np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
        compare(dict(**results,weights=digest(dst)),read(log),'V95 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
