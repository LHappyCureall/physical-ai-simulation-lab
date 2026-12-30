"""Train a reflected recurrent contact correction using historical records only."""
from argparse import ArgumentParser

import numpy as np
import torch
from torch import nn

from brake_lab.spin_fit import INPUTS, distance
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import spin
from .spin_windows import DIR, checked, join, masks

SEED = 148043
EPOCHS = 72


def records():
    d = join(checked(DIR))
    parent = spin.prior.load()
    parts = [spin.signals(parent,*(d[k][i:i+256] for k in INPUTS))
             for i in range(0,len(d['h']),256)]
    s = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    o = spin.observe(*(d[k] for k in spin.PAST),d['props'])
    baseline = spin.prior.predict(parent,s,o)
    valid = d['h'][:,None]>np.arange(4)
    groups = {k:v[:,None]&valid for k,v in masks(d).items()}
    return d,s,o,baseline,groups


def ensemble(x,odd,target,reverse,severe,high,fit):
    center = x[fit].mean(0)
    center[:odd] = 0.
    span = np.sqrt(((x[fit]-center)**2).mean(0)).clip(.03)
    mirror = np.where(np.arange(x.shape[-1])<odd,-1.,1.)
    net = dict(center=center,span=span,mirror=mirror)
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32)
    features = tensor(spin.tensor(net,x))
    labels = tensor(np.stack((reverse,severe),axis=-1))
    angles = tensor(target)
    weight = tensor(fit*(1.+.5*high[:,None])*np.array([1.,1.2,1.5,2.]))
    ids = torch.tensor(np.flatnonzero(fit[:,0]))
    models,history = [],[]
    for j in range(spin.MEMBERS):
        torch.manual_seed(SEED+j)
        body = nn.RNN(x.shape[-1],spin.WIDTH,batch_first=True)
        head = nn.Linear(spin.WIDTH,4)
        with torch.no_grad():
            head.bias[2:] = tensor([-1.,-2.8])
        params = [*body.parameters(),*head.parameters()]
        opt = torch.optim.AdamW(params,lr=.002,weight_decay=.075)
        losses = []
        for epoch in range(EPOCHS):
            acc = []
            for i in ids[torch.randperm(len(ids))].split(192):
                xx = features[i]
                a,b = head(body(torch.cat((xx,xx*tensor(mirror))))[0]).chunk(2)
                step,level = torch.tanh(.5*(a-b)[...,:2]).unbind(-1)
                delta = 20.*step.cumsum(1)+10.*level
                residual = torch.deg2rad(delta-angles[i])
                angular = torch.sqrt(.0025+2.*(1.-residual.cos()))
                aux = nn.functional.binary_cross_entropy_with_logits(
                    .5*(a+b)[...,2:],labels[i],reduction='none')
                loss = ((angular+.04*aux.sum(-1)+.002*level.square())*weight[i]).sum()/weight[i].sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params,1.)
                opt.step()
                acc.append(loss.item())
            losses.append(float(np.mean(acc)))
        wi,wh,b1,b2,out,bias = (t.detach().numpy().astype(float) for t in params)
        models.append(dict(input=wi.T,memory=wh.T,bias=(b1+b2)[None],readout=out.T,offset=bias[None]))
        history.append(losses)
    net.update({k:np.stack([r[k] for r in models]) for k in models[0]})
    return net,history


def calibrate(net,x,p,actual,rev,high,tune):
    change,uncertainty,raw = spin.estimate(net,x)
    grid = np.arange(5)*.25
    def accuracy(t):
        q = spin.rotate(p['quaternion'],np.radians((change*t).clip(-35.,35.)))
        return distance(q,actual)
    errors = np.stack([accuracy(t) for t in grid],-1)
    def criterion(k):
        error = errors[tune[:,k],k]
        idx = high[tune[:,k]]
        return .75*error.mean(0)+.25*error[idx].mean(0)+.12*grid**2
    # A shared gain avoids optimizing against the few full windows in isolation.
    gain = grid[np.mean([criterion(k) for k in range(4)],0).argmin()]
    after = accuracy(gain)
    z = spin.sigmoid(raw[...,0])
    mix = min(grid,key=lambda m:np.mean(((1.-m)*p['reverse_prob']+m*z-rev)[tune]**2))
    label = after>spin.TAIL
    base = spin.logit(p['prob'])
    def loss(r):
        a = base[tune]+r*(raw[...,1]-base)[tune]
        return np.mean(np.logaddexp(0.,a)-a*label[tune])
    risk = min(grid,key=loss)
    offset,width = [],[]
    for k in range(4):
        i = tune[:,k]
        a = base[i,k]+risk*(raw[i,k,1]-base[i,k])
        offset_k = 0.
        for _ in range(8):
            prob = spin.sigmoid(a+offset_k)
            offset_k -= ((prob-label[i,k]).sum()+10.*offset_k)/((prob*(1.-prob)).sum()+10.)
        ratio = after[i,k]/np.hypot(p['radius'][i,k],gain*uncertainty[i,k]).clip(.1)
        width.append(.5+.5*np.quantile(ratio,.9).clip(.75,1.5))
        offset.append(offset_k)
    net.update(gain=np.full(4,gain),mix=np.array(mix),risk=np.array(risk),
               offset_risk=np.array(offset),width=np.array(width))
    return [criterion(k).tolist() for k in range(4)]


def train(d,s,o,p,groups):
    x,odd = spin.features(s,o,p)
    actual = d['actual'][:,:,0,3:]
    target = np.degrees(spin.wrap(spin.yaw(actual)-spin.yaw(p['quaternion'])))
    high = np.array([key.split('/')[1]=='high' for key in d['key']])
    reverse = spin.prior.reversed_spin(d['profile'])
    err = distance(p['quaternion'],actual)
    net,history = ensemble(x,odd,target,reverse,err>spin.TAIL,high,groups['fit'])
    objective = calibrate(net,x,p,actual,reverse,high,groups['tune'])
    z = spin.predict(net,s,o,parent=p)
    after = distance(z['quaternion'],actual)
    def summary(mask):
        def scores(e,v):
            r = e[mask]
            y = r>spin.TAIL
            return dict(n=len(r),mean_deg=float(r.mean()),below10=int((r<10.).sum()),
                        severe=int(y.sum()),expected=float(v['prob'][mask].sum()),
                        brier=float(np.mean((v['prob'][mask]-y)**2)),
                        coverage=float(np.mean(r<=v['radius'][mask])),
                        reversal_brier=float(np.mean((v['reverse_prob'][mask]-reverse[mask])**2)))
        return dict(v142=scores(err,p),v148=scores(after,z))
    scores = {name:[{key:summary(m&(np.arange(4)==k)&filter_mask) for key,filter_mask in
                     [('all',True),('high',high[:,None]),('reversal',reverse)]}
                    for k in range(4)] for name,m in groups.items()}
    report = dict(parent=digest(spin.PARENT),archive=digest(DIR/'calibration.npz'),
                  seed=SEED,epochs=EPOCHS,history=history,objective=objective,
                  gain=net['gain'].tolist(),mix=float(net['mix']),risk=float(net['risk']),
                  offset=net['offset_risk'].tolist(),width=net['width'].tolist(),scores=scores)
    return net,report


def main(publish=False,dry=False):
    path,meta = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dry or path.exists() or meta.exists()):
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,report = train(*records())
    print('Gain',report['gain'],'reversal',report['mix'],'tail',report['risk'])
    print('Tune objectives',report['objective'])
    for name,rows in report['scores'].items():
        print(name,[[[round(r[key][v]['mean_deg'],3) for v in ('v142','v148')]
                      for key in ('all','high','reversal')] for r in rows])
    if publish:
        np.savez_compressed(path,**net,parent=report['parent'])
        save(meta,dict(**report,weights=digest(path)))
    elif not dry:
        existing = spin.load(path)
        for k,v in net.items():
            np.testing.assert_allclose(v,existing[k],atol=1.e-7,rtol=0.)
        compare(dict(**report,weights=digest(path)),read(meta),'V148 learning')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    main(**vars(cli.parse_args()))
