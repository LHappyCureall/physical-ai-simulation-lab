"""Train a bounded recurrent yaw correction and calibrate the >30° event."""
from argparse import ArgumentParser
from itertools import product

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn

from finale_lab.spin_fit import distance, INPUTS, calibration
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import tail
from .tail_windows import DIR, join, masks

SEED = 131039
EPOCHS = 50


def records():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'calibration.npz')!=read(DIR/'calibration.json')['archive']:
        raise ValueError('V128 archive changed')
    with np.load(DIR/'calibration.npz',allow_pickle=False) as z:
        data = join(z)
    parent = tail.prior.load()
    parts = [tail.signals(parent['prior']['prior']['prior']['prior']['prior'],
                          *(data[k][i:i+256] for k in INPUTS))
             for i in range(0,len(data['h']),256)]
    s = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    s['actual'] = data['actual'][:,:,0,3:]
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    valid = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None]&valid for k,v in masks(data).items()}
    o = tail.observe(*(data[k] for k in tail.PAST),data['props'])
    return s,o,tail.prior.predict(parent,s,o),groups


def train_network(x,angles,errors,fit):
    torch.manual_seed(SEED)
    mean,scale = x[fit].mean(0),x[fit].std(0).clip(.08)
    inputs = torch.tensor(np.clip((x-mean)/scale,-4.,4.),dtype=torch.float32)
    valid = torch.tensor(fit,dtype=torch.float32)
    truth = torch.tensor(angles,dtype=torch.float32)
    labels = torch.tensor(errors>tail.TAIL,dtype=torch.float32)
    spread = torch.tensor(np.log1p(errors),dtype=torch.float32)
    repeated = 1+2*((errors>30.)&fit).any(1)+3*((errors>60.)&fit).any(1)
    rows = np.flatnonzero(fit[:,0])
    batch = np.repeat(rows,repeated[rows])
    inv = torch.tensor(1./repeated,dtype=torch.float32)
    core = nn.RNN(x.shape[-1],tail.WIDTH,batch_first=True)
    head = nn.Linear(tail.WIDTH,4)
    with torch.no_grad():
        head.bias[:] = torch.tensor([0.,0.,-3.,2.])
    params = [*core.parameters(),*head.parameters()]
    opt = torch.optim.AdamW(params,lr=.002,weight_decay=.06)
    epoch_loss = []
    for _ in range(EPOCHS):
        total = 0.
        for indices in torch.randperm(len(batch)).split(192):
            i = batch[indices.numpy()]
            y = head(core(inputs[i])[0])
            a = 20.*torch.tanh(y[...,0])
            b = torch.cumsum(12.*torch.tanh(y[...,1]),1)
            # Pseudo-Huber circular errors remain bounded at a sign wrap.
            def loss(pred):
                d = torch.deg2rad(pred-truth[i])
                rad = torch.atan2(torch.sin(d),torch.cos(d))
                return torch.sqrt(1.+(torch.rad2deg(rad)*.2)**2)-1.
            heading = .45*loss(a)+.45*loss(b)+.1*loss(.5*(a+b))
            binary = nn.functional.binary_cross_entropy_with_logits(
                y[...,2],labels[i],reduction='none',pos_weight=torch.tensor(5.))
            sigma = nn.functional.smooth_l1_loss(y[...,3],spread[i],reduction='none')
            # Correct class replay in the auxiliary losses. Heading retains a modest tail weight.
            obj = heading*inv[i,None].sqrt() + (.6*binary+.4*sigma)*inv[i,None]
            value = (obj*valid[i]).sum()/valid[i].sum()
            opt.zero_grad()
            value.backward()
            nn.utils.clip_grad_norm_(params,2.)
            opt.step()
            total += value.item()*len(i)
        epoch_loss.append(total/len(batch))
    a,b,c,d,w,q = [v.detach().numpy().astype(float) for v in params]
    net = dict(mean=mean,scale=scale,input=a.T,memory=b.T,bias=c+d,out=w.T,offset=q,
               gain=np.zeros((4,3)),slope=np.zeros(6),intercept=np.zeros(4),quantile=np.ones(4),
               center=np.zeros((4,6)),norm=np.ones((4,6)))
    with torch.no_grad():
        check = head(core(inputs[:32])[0]).numpy()
        np.testing.assert_allclose(check,tail.recurrent(net,x[:32]),atol=5.e-5,rtol=0.)
    return net,dict(seed=SEED,epochs=EPOCHS,loss=epoch_loss,windows=len(rows),
                    endpoints=int(fit.sum()),replayed=len(batch)-len(rows),
                    over_30=int(((errors>30.)&fit).sum()),over_60=int(((errors>60.)&fit).sum()))


def choose(terms,q,actual,tune):
    """Select per-horizon gains, including a zero-change option, on older layouts."""
    grid = np.array(list(product((0.,.1,.25,.5,1.),(0.,.1,.25,.5,1.),(0.,.1,.25,.5))))
    grid = grid[grid[:,:2].sum(1)<=1.]
    result = []
    for k in range(4):
        used = tune[:,k]
        delta = np.clip(terms[used,k]@grid.T,-30.,30.)
        err = distance(tail.rotate(q[used,k,None],np.radians(delta)),actual[used,k,None])
        objective = err.mean(0)+.15*np.maximum(0.,err-30.).mean(0)+.012*abs(delta).mean(0)
        selected = int(np.argmin(np.where(err.mean(0)<=err[:,0].mean()+1.e-8,objective,np.inf)))
        result.append(grid[selected])
    return np.array(result)


def calibrate(x,labels,tune,calib):
    """Partially pooled logistic model with a fresh intercept at each horizon.

    Learn a common monotone combination on tuning data. Adjust only the base
    rates using V128, shrinking sparse horizons toward their tuning estimates.
    """
    center = np.array([x[tune[:,k],k].mean(0) for k in range(4)])
    scale = np.array([x[tune[:,k],k].std(0).clip(.15) for k in range(4)])
    z = (x-center)/scale
    zz = np.concatenate((z,np.broadcast_to(np.eye(4),(*x.shape[:2],4))),axis=-1)
    def solve(mask,init,reg,bounds):
        X,y = zz[mask],labels[mask].astype(float)
        def loss(v):
            a = X@v
            r = v-init
            value = np.sum(np.logaddexp(0.,a)-a*y)+.5*reg@(r*r)
            grad = X.T@(tail.sigmoid(a)-y)+reg*r
            return value,grad
        m = minimize(loss,init,jac=True,bounds=bounds,method='L-BFGS-B')
        if not m.success:
            raise ValueError('Logistic calibration failed')
        return m.x
    base = np.r_[np.zeros(6),[-4.,-3.,-2.5,-2.]]
    tune_fit = solve(tune,base,np.r_[np.full(6,7.),np.ones(4)],
                     [(0.,2.)]*6+[(-9.,0.)]*4)
    fit = solve(calib,tune_fit,np.r_[np.zeros(6),np.full(4,2.)],
                [(float(a),float(a)) for a in tune_fit[:6]]+[(-9.,0.)]*4)
    return center,scale,fit[:6],fit[6:],tune_fit[6:]


def train(s,o,p,groups):
    fit,tune,calib = groups.values()
    true = s['actual']
    err = distance(p['quaternion'],true)
    angles = np.degrees(tail.wrap(tail.yaw(true)-tail.yaw(p['quaternion'])))
    net,history = train_network(tail.features(s,o,p),angles,err,fit)
    def apply():
        return tail.predict(net,s,o,parent=p)
    net['gain'] = choose(apply()['terms'],p['quaternion'],true,tune)
    z = apply()
    after = distance(z['quaternion'],true)
    inputs = tail.predictors(z['raw'],p)
    net['center'],net['norm'],net['slope'],net['intercept'],before = calibrate(
        inputs,after>tail.TAIL,tune,calib)
    pooled = calibration({k:s[k][calib] for k in ('layout','horizon')},after[calib]/z['scale'][calib])
    net['quantile'] = np.asarray([r['quantile'] for r in pooled])
    z = apply()
    def scores(mask):
        result = []
        for k in range(4):
            j = mask[:,k]
            def metric(y,v):
                t = y[j,k]
                hit = t>tail.TAIL
                prob = np.clip(v['prob'][j,k],1.e-9,1.-1.e-9)
                return dict(windows=len(t),mean_deg=float(t.mean()),extreme=int(hit.sum()),
                            expected=float(prob.sum()),brier=float(np.mean((prob-hit)**2)),
                            log_loss=float(-np.mean(np.log(np.where(hit,prob,1.-prob)))),
                            coverage=float(np.mean(t<=v['radius'][j,k])))
            result.append(dict(v127=metric(err,p),v131=metric(after,z)))
        return result
    return net,dict(training=history,gain=net['gain'].tolist(),slope=net['slope'].tolist(),
                    tune_log_odds=before.tolist(),log_odds=net['intercept'].tolist(),
                    radius=pooled,parent=digest(tail.PARENT),archive=digest(DIR/'calibration.npz'),
                    scores={label:scores(mask) for label,mask in groups.items()})


def main(publish=False,dry=False):
    if publish and dry:
        raise ValueError('Choose a single mode')
    path,report = DIR/'weights.npz',DIR/'fit.json'
    if publish and (path.exists() or report.exists()):
        raise FileExistsError(path)
    net,receipt = train(*records())
    print('gains',receipt['gain'],'slopes',receipt['slope'])
    print('calibration',receipt['scores']['calibration'][-1])
    if publish:
        np.savez_compressed(path,**net,parent=receipt['parent'])
        save(report,dict(**receipt,weights=digest(path)))
    elif not dry:
        with np.load(path,allow_pickle=False) as z:
            if str(z['parent'])!=receipt['parent']:
                raise ValueError('Different parent')
            for k,v in net.items():
                np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
        compare(dict(**receipt,weights=digest(path)),read(report),'V131 learning')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    main(**vars(cli.parse_args()))
