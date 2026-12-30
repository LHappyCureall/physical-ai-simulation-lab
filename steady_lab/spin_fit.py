"""V155. Train a signed recurrent correction, reversal and rare-event heads."""
from argparse import ArgumentParser
import numpy as np
import torch
from torch import nn

from belief_lab.spin_fit import INPUTS,distance,labels
from brake_lab.spin import between,recoil
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import spin
from .spin_windows import DIR,checked,join,masks


SEED = 155061
EPOCHS = 32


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


def replay_indices(fit,step,severe,reverse):
    """Replay complete prefixes ending in rare events. Ignore future padding."""
    rare = ((np.abs(step)>spin.TAIL)|severe|reverse)&fit
    normal = np.flatnonzero(fit[:,0])
    extra = np.flatnonzero(rare.any(1))
    return np.r_[normal,extra],rare


def fit(x,residual,step,severe,reversal,switch,opposing,mask,seed):
    torch.manual_seed(seed)
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32)
    if x.shape[-1]!=spin.FEATURES:
        raise ValueError('Bad feature count')
    center = x[mask].mean(0)
    center[:spin.ODD] = 0.
    span = np.sqrt(((x[mask]-center)**2).mean(0)).clip(.03)
    mirror = np.where(np.arange(x.shape[-1])<spin.ODD,-1.,1.)
    features = tensor(np.clip((x-center)/span,-4.,4.))
    signs = tensor([-1.,-1.,-1.,1.,1.,1.])
    events = tensor(np.stack((reversal,severe,switch),-1))
    angle,recoil_target = map(tensor,(residual,opposing))
    order,rare = replay_indices(mask,step,severe,reversal)
    ids = torch.tensor(order)
    # Emphasize long rollouts, with a limited 1.4x replay weight for rare paths.
    weight = tensor(mask*np.where(rare.any(1,keepdims=True),.7,1.)*np.array([1.,1.25,1.5,2.]))
    body = nn.RNN(x.shape[-1],spin.WIDTH,batch_first=True)
    head = nn.Linear(spin.WIDTH,spin.OUTPUT)
    with torch.no_grad():
        head.bias[3:] = tensor([-1.,-2.7,-1.])
    params = [*body.parameters(),*head.parameters()]
    opt = torch.optim.AdamW(params,lr=.002,weight_decay=.06)
    history = []
    for _ in range(EPOCHS):
        losses = []
        for i in ids[torch.randperm(len(ids))].split(192):
            xx = features[i]
            a,b = head(body(torch.cat((xx,xx*tensor(mirror))))[0]).chunk(2)
            y = .5*(a+b*signs)
            reverse = y[...,3].sigmoid()
            recoil_deg = y[...,2].tanh()*20.
            step_deg = 10.*y[...,1].tanh()+reverse*recoil_deg
            endpoint = (15.*y[...,0].tanh()+step_deg.cumsum(1)).clamp(-60.,60.)
            def angular(deg):
                return (.0025+2.*(1.-torch.deg2rad(deg).cos())).sqrt()
            error = endpoint-angle[i]
            delta = torch.diff(error,dim=1,prepend=torch.zeros_like(error[:,:1]))
            retro = events[i,:,0]*angular(recoil_deg-recoil_target[i])
            scores = nn.functional.binary_cross_entropy_with_logits(y[...,3:],events[i],reduction='none')
            scores[:,0,2] = 0.
            objective = angular(error)+.3*angular(delta)+.20*retro+scores@tensor([.16,.20,.08])
            loss = (objective*weight[i]).sum()/weight[i].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    wi,wh,b1,b2,out,bias = (t.detach().numpy().astype(float) for t in params)
    net = dict(input=wi.T,memory=wh.T,bias=b1+b2,readout=out.T,offset=bias,
               center=center,span=span,mirror=mirror)
    return net,dict(seed=seed,epochs=EPOCHS,loss=history,fit_windows=int(mask[:,0].sum()),
                    replay_windows=int(rare.any(1).sum()),rare_endpoints=int(rare.sum()),
                    reversals=int((mask&reversal).sum()),severe=int((mask&severe).sum()),
                    large_turns=int((mask&(abs(step)>spin.TAIL)).sum()))


def calibrate(net,x,p,actual,reverse,switch,tune):
    raw = spin.latent(net,x)
    change = np.radians(spin.heads(raw)[0])
    grid = np.linspace(0.,1.,9)
    def error(t):
        return distance(spin.rotate(p['quaternion'],change*t),actual)
    errors = np.stack([error(t) for t in grid],-1)
    means = np.stack([errors[tune[:,i],i].mean(0) for i in range(4)])
    shared = means.mean(0)
    net['gain'] = np.array(grid[shared.argmin()])
    after = error(net['gain'])
    events = np.stack((reverse,after>spin.TAIL,switch),-1)
    parent = np.stack((p['reverse_prob'],p['prob'],p['switch_prob']),-1)
    initial = spin.logit(parent)
    delta = raw[...,3:]-initial
    valid = np.broadcast_to(tune[:,:,None],events.shape).copy()
    valid[:,0,2] = False
    def calibrated(g):
        logits = initial+delta*g
        offsets = np.zeros((4,3))
        for _ in range(8):
            prob = spin.sigmoid(logits+offsets)
            den = ((prob*(1.-prob))*valid).sum(0)+10.
            offsets -= (((prob-events)*valid).sum(0)+10.*offsets)/den
        a = logits+offsets
        return ((np.logaddexp(0.,a)-events*a)*valid).sum((0,1))/valid.sum((0,1)),offsets
    scores = [calibrated(g) for g in grid]
    losses = np.stack([r[0] for r in scores])
    net['mix'] = grid[losses.argmin(0)]
    _,offsets = calibrated(net['mix'])
    width = []
    for k in range(4):
        i = tune[:,k]
        ratio = after[i,k]/p['radius'][i,k].clip(.1)
        width.append(.5+.5*np.quantile(ratio,.9).clip(.75,1.5))
    net.update(offsets=np.array(offsets),width=np.array(width))
    return dict(gain=float(net['gain']),mix=net['mix'].tolist(),means=means.tolist(),
                grid=grid.tolist(),objective=shared.tolist(),logloss=losses.tolist())


def train(d,s,o,p,groups):
    x = spin.features(s,o,p)
    actual = d['actual'][:,:,0,3:]
    heading = spin.yaw(actual)
    target = np.degrees(spin.wrap(np.diff(heading,axis=1,prepend=s['initial139'])))
    residual = np.degrees(spin.wrap(heading-spin.yaw(p['quaternion'])))
    err = distance(p['quaternion'],actual)
    reverse = spin.reversed_spin(d['profile'])
    switch = between(d['profile'])
    recoil_deg = recoil(d['profile'],s['inertia'])
    runs = [fit(x,residual,target,err>spin.TAIL,reverse,switch,recoil_deg,groups['fit'],SEED+j)
            for j in range(spin.MEMBERS)]
    history = {k:v for k,v in runs[0][1].items() if k not in ('seed','loss')}
    history.update(runs=[dict(seed=h['seed'],loss=h['loss']) for _,h in runs])
    net = {k:(v if k in ('center','span','mirror') else np.stack([m[k] for m,_ in runs]))
           for k,v in runs[0][0].items()}
    net['bias'] = net['bias'][:,None,None]
    net['offset'] = net['offset'][:,None]
    objective = calibrate(net,x,p,actual,reverse,switch,groups['tune'])
    z = spin.predict(net,s,o,parent=p)
    after = distance(z['quaternion'],actual)
    high = np.asarray([key.split('/')[1]=='high' for key in d['key']])
    def summary(mask):
        def scores(e,v):
            r = e[mask]
            if not len(r):
                return dict(n=0)
            y = r>spin.TAIL
            return dict(n=len(r),mean_deg=float(r.mean()),below10=int((r<10.).sum()),
                        severe=int(y.sum()),expected=float(v['prob'][mask].sum()),
                        brier=float(np.mean((v['prob'][mask]-y)**2)),
                        coverage=float(np.mean(r<=v['radius'][mask])),
                        reversal=int(reverse[mask].sum()),predicted=float(v['reverse_prob'][mask].sum()),
                        reversal_brier=float(np.mean((v['reverse_prob'][mask]-reverse[mask])**2)),
                        switch=int(switch[mask].sum()),
                        switch_brier=float(np.mean((v['switch_prob'][mask]-switch[mask])**2)))
        return dict(v150=scores(err,p),v155=scores(after,z))
    scores = {name:[{key:summary(m&(np.arange(4)==k)&filter_mask) for key,filter_mask in
                     [('all',True),('high',high[:,None]),('reversal',reverse),('large_turn',abs(target)>30.)]}
                    for k in range(4)] for name,m in groups.items()}
    report = dict(parent=digest(spin.PARENT),archive=digest(DIR/'calibration.npz'),
                  training=history,calibration=objective,scores=scores)
    return net,report


def main(publish=False,dry=False):
    path,meta = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dry or path.exists() or meta.exists()):
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,report = train(*records())
    print('Training',report['training']['replay_windows'],'rare windows')
    print('Tune',report['calibration'])
    for name,rows in report['scores'].items():
        if dry and name=='check':
            continue
        print(name,[[[round(r['all'][v][k],4) for v in ('v150','v155')]
                      for k in ('mean_deg','reversal_brier','brier','switch_brier')] for r in rows])
    if publish:
        np.savez_compressed(path,**net,parent=report['parent'])
        save(meta,dict(**report,weights=digest(path)))
    elif not dry:
        existing = spin.load(path)
        for k,v in net.items():
            np.testing.assert_allclose(v,existing[k],atol=1.e-7,rtol=0.)
        compare(dict(**report,weights=digest(path)),read(meta),'V155 learning')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    main(**vars(cli.parse_args()))
