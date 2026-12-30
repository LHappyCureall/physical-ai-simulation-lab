"""Learn three conditional rotation hypotheses with an additional rare-event pass."""
from argparse import ArgumentParser
import numpy as np
import torch
from torch import nn

from brake_lab.spin_fit import INPUTS,distance
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import spin
from .spin_windows import DIR, checked, join, masks

SEED = 150069
EPOCHS = 36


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


def labels(peak):
    return np.where(peak < -spin.MIN_SPIN,0,np.where(peak > spin.MIN_SPIN,2,1))


def replay_indices(fit,step,severe):
    # Replay the entire causal history of any event with a large turn or a large error.
    rare = ((np.abs(step)>spin.TAIL)|severe)&fit
    normal = np.flatnonzero(fit[:,0])
    extra = np.flatnonzero(rare.any(1))
    return np.r_[normal,extra],rare


def fit(x,odd,step,peak,severe,inertia,mask):
    torch.manual_seed(SEED)
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32)
    center = x[mask].mean(0)
    center[:odd] = 0.
    span = np.sqrt(((x[mask]-center)**2).mean(0)).clip(.03)
    mirror = np.where(np.arange(x.shape[-1])<odd,-1.,1.)
    features = tensor(np.clip((x-center)/span,-4.,4.))
    send = np.array([2,1,0,5,4,3,8,7,6,11,10,9,12])
    signs = np.array([1,1,1,1,-1,1,1,1,1,-1,-1,-1,1.])
    choice = torch.tensor(labels(peak))
    z,arc,event = map(tensor,(peak,step,severe))
    inv = tensor((.001*180./np.pi)/inertia)
    order,rare = replay_indices(mask,step,severe)
    ids = torch.tensor(order)
    # Cap matched rare windows at 1.5x their ordinary contribution.
    weight = tensor(mask*np.where(rare.any(1,keepdims=True),.75,1.)*np.array([1.,1.25,1.5,2.]))
    body = nn.RNN(x.shape[-1],spin.WIDTH,batch_first=True)
    head = nn.Linear(spin.WIDTH,spin.OUTPUT)
    with torch.no_grad():
        head.bias[:3] = tensor([0.,-2.,0.])
        head.bias[12] = -2.7
    params = [*body.parameters(),*head.parameters()]
    opt = torch.optim.AdamW(params,lr=.002,weight_decay=.05)
    history = []
    for epoch in range(EPOCHS):
        losses = []
        for i in ids[torch.randperm(len(ids))].split(192):
            xx = features[i]
            a,b = head(body(torch.cat((xx,xx*tensor(mirror))))[0]).chunk(2)
            y = .5*(a+b[...,send]*tensor(signs))
            mass = y[...,:3].softmax(-1)
            aa,bb,cc = y[...,3:6].unbind(-1)
            close = spin.MIN_SPIN
            peaks = torch.stack((-close-nn.functional.softplus(aa),close*bb.tanh(),
                                 close+nn.functional.softplus(cc)),-1)
            duration = .025+.095*y[...,6:9].sigmoid()
            turns = (peaks*duration*inv[i,:,None]).clamp(-90.,90.)+18.*y[...,9:12].tanh()
            def select(a):
                return a.gather(-1,choice[i,...,None]).squeeze(-1)
            def angular(deg):
                return (.0025+2.*(1.-torch.deg2rad(deg).cos())).sqrt()
            step_error = (mass*turns).sum(-1)-arc[i]
            endpoint = angular(step_error.cumsum(1))
            slope = angular(step_error)
            moment = nn.functional.smooth_l1_loss(select(peaks),z[i],beta=.15,reduction='none')
            sign = -select(y[...,:3].log_softmax(-1))
            heading = angular(select(turns)-arc[i])
            tail = nn.functional.binary_cross_entropy_with_logits(y[...,12],event[i],reduction='none')
            objective = endpoint+.5*slope+.33*heading+.10*sign+.12*moment+.08*tail
            loss = (objective*weight[i]).sum()/weight[i].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    wi,wh,b1,b2,out,bias = (t.detach().numpy().astype(float) for t in params)
    net = dict(input=wi.T,memory=wh.T,bias=b1+b2,readout=out.T,offset=bias,
               center=center,span=span,mirror=mirror,indices=send,signs=signs)
    return net,dict(seed=SEED,epochs=EPOCHS,loss=history,fit_windows=int(mask[:,0].sum()),
                    replay_windows=int(rare.any(1).sum()),rare_endpoints=int(rare.sum()))


def calibrate(net,x,p,s,actual,peak,tune):
    raw = spin.latent(net,x)
    def nll(temp):
        mass = spin.hypotheses(raw,s['inertia'],temp)['angular_mass']
        score = np.take_along_axis(mass,labels(peak)[...,None],axis=-1)[...,0]
        return -np.mean(np.log(score[tune].clip(1.e-9)))
    temp = min([.75,1.,1.25,1.5,2.],key=nll)
    net['temperature'] = np.array(temp)
    m = spin.hypotheses(raw,s['inertia'],temp)
    change = spin.correction(s,p,m)
    grid = np.linspace(0.,1.,9)
    def error(t):
        q = spin.rotate(p['quaternion'],(change*t).clip(-np.pi/2,np.pi/2))
        return distance(q,actual)
    errors = np.stack([error(t) for t in grid],-1)
    means = np.stack([errors[tune[:,i],i].mean(0) for i in range(4)])
    # A single gain for all horizons, weighting each horizon equally.
    shared = means.mean(0)
    net['gain'] = np.array(grid[shared.argmin()])
    after = error(net['gain'])
    label = after>spin.TAIL
    base = spin.prior.logit(p['prob'])
    def loss(r):
        a = base[tune]+r*(m['risk_logit']-base)[tune]
        return np.mean(np.logaddexp(0.,a)-a*label[tune])
    risk = min(grid,key=loss)
    offset,width = [],[]
    for k in range(4):
        i = tune[:,k]
        a = base[i,k]+risk*(m['risk_logit'][i,k]-base[i,k])
        shift = 0.
        for _ in range(8):
            prob = spin.sigmoid(a+shift)
            shift -= ((prob-label[i,k]).sum()+10.*shift)/((prob*(1.-prob)).sum()+10.)
        ratio = after[i,k]/np.hypot(p['radius'][i,k],.5*m['moment_spread_deg'][i,k]).clip(.1)
        width.append(.5+.5*np.quantile(ratio,.9).clip(.75,1.5))
        offset.append(shift)
    net.update(risk=np.array(risk),adjust=np.array(offset),width=np.array(width))
    return dict(gain=float(net['gain']),temperature=temp,risk=float(risk),
                means=means.tolist(),grid=grid.tolist(),objective=shared.tolist())


def train(d,s,o,p,groups):
    x,odd = spin.features(s,o,p)
    actual = d['actual'][:,:,0,3:]
    peak = d['profile'][:,:,4]
    target = np.degrees(spin.wrap(np.diff(spin.yaw(actual),axis=1,prepend=s['initial139'])))
    err = distance(p['quaternion'],actual)
    net,history = fit(x,odd,target,peak,err>spin.TAIL,s['inertia'],groups['fit'])
    objective = calibrate(net,x,p,s,actual,peak,groups['tune'])
    z = spin.predict(net,s,o,parent=p)
    after = distance(z['quaternion'],actual)
    reverse = spin.reversed_spin(d['profile'])
    classes = labels(peak)
    high = np.asarray([key.split('/')[1]=='high' for key in d['key']])
    def summary(mask):
        def scores(e,v):
            r = e[mask]
            if not len(r):
                return dict(n=0)
            y = r>spin.TAIL
            expected = (v['angular_mass']*v['angular_peak']).sum(-1)
            return dict(n=len(r),mean_deg=float(r.mean()),below10=int((r<10.).sum()),
                        severe=int(y.sum()),expected=float(v['prob'][mask].sum()),
                        brier=float(np.mean((v['prob'][mask]-y)**2)),
                        coverage=float(np.mean(r<=v['radius'][mask])),
                        peak_mae=float(np.mean(abs(expected[mask]-peak[mask]))),
                        sign_accuracy=float(np.mean(v['angular_mass'].argmax(-1)[mask]==classes[mask])))
        return dict(v148=scores(err,p),v150=scores(after,z))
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
        print(name,[[[round(r[key][v].get('mean_deg',0.),3) for v in ('v148','v150')]
                      for key in ('all','high','reversal')] for r in rows])
    if publish:
        np.savez_compressed(path,**net,parent=report['parent'])
        save(meta,dict(**report,weights=digest(path)))
    elif not dry:
        existing = spin.load(path)
        for k,v in net.items():
            np.testing.assert_allclose(v,existing[k],atol=1.e-7,rtol=0.)
        compare(dict(**report,weights=digest(path)),read(meta),'V150 learning')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    main(**vars(cli.parse_args()))
