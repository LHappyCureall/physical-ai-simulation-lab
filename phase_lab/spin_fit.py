"""V139. Train reversal-aware yaw residuals and calibrate on previous releases only."""
from argparse import ArgumentParser
from itertools import product

import numpy as np
import torch
from torch import nn

from finale_lab.spin_fit import distance, INPUTS, calibration
from focus_lab.tail_fit import calibrate
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from . import spin
from .spin_windows import DIR, join, masks

SEED = 139031
EPOCHS = 55


def records():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'calibration.npz')!=read(DIR/'calibration.json')['archive']:
        raise ValueError('V139 archive changed')
    with np.load(DIR/'calibration.npz',allow_pickle=False) as z:
        data = join(z)
    parent = spin.prior.load()
    base = spin.base(parent)
    parts = [spin.signals(base,*(data[k][i:i+256] for k in INPUTS))
             for i in range(0,len(data['h']),256)]
    s = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    s['actual'] = data['actual'][:,:,0,3:]
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    valid = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None]&valid for k,v in masks(data).items()}
    o = spin.observe(*(data[k] for k in spin.PAST),data['props'])
    return s,o,spin.prior.predict(parent,s,o),data['profile'],groups


def consistency(o,fit):
    """Fit a robust response to completed contact, once per prefix endpoint."""
    select = np.arange(o['mask'].shape[1])==o['mask'].sum(1,keepdims=True)-1
    select &= fit[:,:1]
    a = spin.response(o)[select]
    y = o['odd'][select,0]
    weight = np.ones_like(y)
    for _ in range(6):
        left = a.T*weight
        coef = np.linalg.solve(left@a+np.eye(a.shape[1]),left@y)
        resid = spin.wrap(y-a@coef)
        limit = max(.03,np.quantile(abs(resid),.80))
        weight = 1./np.hypot(1.,resid/limit)
    return dict(response=coef,cutoff=np.asarray(limit))


def fit_network(s,o,p,rev,angles,errors,fit):
    torch.manual_seed(SEED)
    net = consistency(o,fit)
    def tensor(x):
        return torch.tensor(x,dtype=torch.float32)
    def norm(x,mask,tag):
        a,b = x[mask].mean(0),x[mask].std(0).clip(.04)
        net[tag+'_center'],net[tag+'_span'] = a,b
        return tensor(np.clip((x-a)/b,-5.,5.))
    x = norm(spin.physical(s,p),fit,'body')
    state = spin.filter_state(net,o)
    v = norm(state,fit[:,0],'eye')
    valid,reverse,truth = map(tensor,(fit,rev,angles))
    severe = tensor(errors>spin.TAIL)
    width = tensor(np.log1p(errors))
    init = nn.Linear(spin.CONTEXT,spin.WIDTH)
    dynamics = nn.RNN(spin.FEATURES,spin.WIDTH,batch_first=True)
    head = nn.Linear(spin.WIDTH,spin.OUTPUT)
    with torch.no_grad():
        head.bias[0] = -1.
        head.bias[4:] = torch.tensor([-3.,2.])
    params = [*init.parameters(),*dynamics.parameters(),*head.parameters()]
    optimizer = torch.optim.AdamW(params,lr=.002,weight_decay=.05)
    epoch_loss = []
    rows = np.flatnonzero(fit[:,0])
    def forward(i):
        initial = init(v[i]).tanh().unsqueeze(0)
        return head(dynamics(x[i],initial)[0])
    bce = nn.functional.binary_cross_entropy_with_logits
    for _ in range(EPOCHS):
        total = 0.
        for indices in torch.randperm(len(rows)).split(192):
            i = rows[indices.numpy()]
            y = forward(i)
            odds = y[...,0]
            event = bce(odds,reverse[i],reduction='none')
            branches = 25.*y[...,1:3].tanh()
            d = branches[...,1]-branches[...,0]
            mixture = branches[...,0]+odds.sigmoid()*d
            selected = branches[...,0]+reverse[i]*d
            direct = 20.*y[...,3].tanh()
            def circular(z):
                a = torch.deg2rad(z-truth[i])
                d = torch.rad2deg(torch.atan2(torch.sin(a),torch.cos(a)))
                return torch.sqrt(1.+(d*.2)**2)-1.
            heading = .4*circular(mixture)+.35*circular(selected)+.25*circular(direct)
            tail = bce(y[...,4],severe[i],reduction='none',pos_weight=torch.tensor(3.))
            scale = nn.functional.smooth_l1_loss(y[...,5],width[i],reduction='none')
            obj = heading+.8*event+.4*tail+.35*scale
            loss = (obj*valid[i]).sum()/valid[i].sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,2.)
            optimizer.step()
            total += float(loss.detach())*len(i)
        epoch_loss.append(total/len(rows))
    a,b,e,f,g,h,w,q = [v.detach().numpy().astype(float) for v in params]
    net.update(eye=a.T,eye_bias=b,input=e.T,memory=f.T,bias=g+h,
               readout=w.T,offset=q,temperature=np.array(1.),adjust=np.zeros(4),
               gain=np.zeros((4,4)),slope=np.zeros(6),intercept=np.zeros(4),
               quantile=np.ones(4),center=np.zeros((4,6)),norm=np.ones((4,6)))
    with torch.no_grad():
        check = forward(rows[:32]).numpy()
        pred = spin.recurrent(net,spin.physical(s,p),state)
        np.testing.assert_allclose(check,pred[rows[:32]],atol=5.e-5,rtol=0.)
    return net,dict(seed=SEED,epochs=EPOCHS,loss=epoch_loss,windows=len(rows),
                    endpoints=int(fit.sum()),reversals=int(rev[fit].sum()),
                    cutoff_rad=float(net['cutoff']))


def choose(terms,q,actual,fit,tune,calib):
    """Select a bounded aggregate on development sets, penalizing fit drift."""
    grid = np.array(list(product((0.,.1,.25,.5,1.),(0.,-.25,.25,.5,1.),
                                 (0.,.1,.25,.5,.75,1.),(0.,.1,.25,.5,.75,1.))))
    grid = grid[(abs(grid[:,:2]).sum(1)<=1.)&(grid[:,2:].sum(1)<=1.)]
    result = []
    for k in range(4):
        scores = []
        for mask in (fit,tune,calib):
            valid = mask[:,k]
            delta = np.clip(terms[valid,k]@grid.T,-40.,40.)
            err = distance(spin.rotate(q[valid,k,None],np.radians(delta)),actual[valid,k,None])
            scores.append(err.mean(0)-err[:,0].mean())
        objective = np.maximum(scores[1],scores[2])+.12*np.maximum(scores[0],0.)
        result.append(grid[objective.argmin()])
    return np.array(result)


def reverse_scale(logits,target,tune,calib):
    def loss(t):
        x = logits[tune]/t
        return (np.logaddexp(0.,x)-x*target[tune]).mean()
    temp = min((.75,1.,1.25,1.5,2.),key=loss)
    # A common finite-sample shrinkage prior keeps sparse intercepts near zero.
    offset = np.zeros(4)
    for k in range(4):
        mask = calib[:,k]
        x,y = logits[mask,k]/temp,target[mask,k]
        for _ in range(8):
            p = spin.sigmoid(x+offset[k])
            offset[k] -= ((p-y).sum()+6.*offset[k])/((p*(1.-p)).sum()+6.)
    return np.asarray(temp),offset


def train(s,o,p,profile,groups):
    fit,tune,calib = groups.values()
    true = s['actual']
    err = distance(p['quaternion'],true)
    angles = np.degrees(spin.wrap(spin.yaw(true)-spin.yaw(p['quaternion'])))
    rev = spin.reversed_spin(profile)
    net,history = fit_network(s,o,p,rev,angles,err,fit)
    def apply(**kw):
        return spin.predict(net,s,o,parent=p,**kw)
    net['temperature'],net['adjust'] = reverse_scale(apply()['raw'][...,0],rev,tune,calib)
    net['gain'] = choose(apply()['terms'],p['quaternion'],true,fit,tune,calib)
    z = apply()
    after = distance(z['quaternion'],true)
    inputs = spin.risk_features(p,z['raw'],z['reverse_prob'])
    net['center'],net['norm'],net['slope'],net['intercept'],before = calibrate(
        inputs,after>spin.TAIL,tune,calib)
    pooled = calibration({k:s[k][calib] for k in ('layout','horizon')},after[calib]/z['scale'][calib])
    net['quantile'] = np.asarray([r['quantile'] for r in pooled])
    z = apply()
    controls = {k:distance(apply(**{k:True})['quaternion'],true) for k in ('blind','ungated','no_reverse')}
    def scores(mask):
        result = []
        for k in range(4):
            j = mask[:,k]
            def metric(y,v):
                t = y[j,k]
                hit = t>spin.TAIL
                prob = np.clip(v['prob'][j,k],1.e-9,1.-1.e-9)
                return dict(windows=len(t),mean_deg=float(t.mean()),extreme=int(hit.sum()),
                            expected=float(prob.sum()),brier=float(np.mean((prob-hit)**2)),
                            log_loss=float(-np.mean(np.log(np.where(hit,prob,1.-prob)))),
                            coverage=float(np.mean(t<=v['radius'][j,k])))
            y = rev[j,k]
            q = z['reverse_prob'][j,k]
            result.append(dict(v135=metric(err,p),v139=metric(after,z),reversals=int(y.sum()),
                               predicted=float(q.sum()),brier=float(np.mean((q-y)**2)),
                               gain=float(z['visual_gain'][j,k].mean()),
                               controls={name:float(v[j,k].mean()) for name,v in controls.items()}))
        return result
    return net,dict(training=history,gain=net['gain'].tolist(),slope=net['slope'].tolist(),
                    temperature=float(net['temperature']),reverse_adjust=net['adjust'].tolist(),
                    tune_log_odds=before.tolist(),log_odds=net['intercept'].tolist(),radius=pooled,
                    parent=digest(spin.PARENT),archive=digest(DIR/'calibration.npz'),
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
        compare(dict(**receipt,weights=digest(path)),read(report),'V139 learning')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    main(**vars(cli.parse_args()))
