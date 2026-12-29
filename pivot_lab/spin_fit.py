"""V135. Supervise signed angular momentum profiles, recursively correct yaw and calibrate risk."""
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

SEED = 135037
EPOCHS = 60


def records():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'calibration.npz')!=read(DIR/'calibration.json')['archive']:
        raise ValueError('V135 archive changed')
    with np.load(DIR/'calibration.npz',allow_pickle=False) as z:
        data, profile = join(z), z['profile']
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
    return s,o,spin.prior.predict(parent,s,o),profile,groups


def labels(profile):
    x = profile[...,4]
    return 1+(x>spin.MIN_SPIN).astype(int)-(x < -spin.MIN_SPIN).astype(int)


def fit_network(s,o,p,profile,angles,errors,fit):
    torch.manual_seed(SEED)
    net = {}
    def tensor(x):
        return torch.tensor(x,dtype=torch.float32)
    def norm(x,mask,tag):
        a,b = x[mask].mean(0),x[mask].std(0).clip(.06)
        net[tag+'_center'],net[tag+'_span'] = a,b
        return tensor(np.clip((x-a)/b,-5.,5.))
    x = norm(spin.physical(s,p),fit,'body')
    v = norm(spin.visual(o),o['mask']&fit[:,:1],'eye')
    last = torch.tensor(o['mask'].sum(1)-1)
    if (last<0).any():
        raise ValueError('Training requires a measured prefix')
    valid = tensor(fit)
    code = torch.tensor(labels(profile),dtype=torch.long)
    curve = tensor(profile)
    base = tensor(spin.integral(p['angular'][...,0,2]))
    inertia = tensor(s['inertia'])
    truth = tensor(angles)
    severe = tensor(errors>spin.TAIL)
    width = tensor(np.log1p(errors))
    visual = nn.RNN(spin.VISUAL,spin.WIDTH,batch_first=True)
    dynamics = nn.RNN(spin.FEATURES,spin.WIDTH,batch_first=True)
    head = nn.Linear(spin.WIDTH,spin.OUTPUT)
    with torch.no_grad():
        head.bias[34:] = torch.tensor([-3.,2.])
    params = [*visual.parameters(),*dynamics.parameters(),*head.parameters()]
    optimizer = torch.optim.AdamW(params,lr=.002,weight_decay=.05)
    epoch_loss = []
    rows = np.flatnonzero(fit[:,0])
    smooth = nn.functional.smooth_l1_loss
    def forward(i):
        visual_trace = visual(v[i])[0]
        state = visual_trace[torch.arange(len(i)),last[i]].unsqueeze(0)
        return head(dynamics(x[i],state)[0])
    for _ in range(EPOCHS):
        total = 0.
        for indices in torch.randperm(len(rows)).split(192):
            i = rows[indices.numpy()]
            y = forward(i)
            shape = y.shape[:2]
            logits = y[...,:3]
            mass = torch.softmax(logits,-1)
            branch = y[...,3:30].reshape(*shape,3,9).clamp(-6.,6.)
            a,b,c = branch[...,4].unbind(-1)
            peak = torch.stack((-spin.MIN_SPIN-nn.functional.softplus(a),
                                spin.MIN_SPIN*b.tanh(), spin.MIN_SPIN+nn.functional.softplus(c)),-1)
            branch = torch.cat([branch[...,:4],peak[...,None],branch[...,5:]],-1)
            selected = branch.gather(2,code[i,...,None,None].expand(-1,-1,1,9)).squeeze(2)
            profile_error = smooth(selected,curve[i],beta=.2,reduction='none').mean(-1)
            sign = nn.functional.cross_entropy(logits.transpose(1,2),code[i],reduction='none')
            integral = .0000125*(branch[...,1:]+branch[...,:-1]).sum(-1)
            delta = torch.rad2deg((integral-base[i,...,None])/inertia[i,...,None]).clamp(-45.,45.)
            increments = 14.*y[...,30:33].tanh()+.25*delta
            mixed = (mass*increments).sum(-1).cumsum(1)
            oracle = increments.gather(2,code[i,...,None]).squeeze(2).cumsum(1)
            direct = 20.*y[...,33].tanh()
            def circular(z):
                a = torch.deg2rad(z-truth[i])
                d = torch.rad2deg(torch.atan2(torch.sin(a),torch.cos(a)))
                return torch.sqrt(1.+(d*.2)**2)-1.
            heading = .3*circular(direct)+.5*circular(mixed)+.2*circular(oracle)
            event = nn.functional.binary_cross_entropy_with_logits(
                y[...,34],severe[i],reduction='none',pos_weight=torch.tensor(4.))
            scale = smooth(y[...,35],width[i],reduction='none')
            obj = heading+.6*sign+2.*profile_error+.3*event+.2*scale
            loss = (obj*valid[i]).sum()/valid[i].sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,2.)
            optimizer.step()
            total += float(loss.detach())*len(i)
        epoch_loss.append(total/len(rows))
    a,b,c,d,e,f,g,h,w,q = [v.detach().numpy().astype(float) for v in params]
    net.update(eye=a.T,feedback=b.T,eye_bias=c+d,input=e.T,memory=f.T,bias=g+h,
               readout=w.T,offset=q,temperature=np.array(1.),
               gain=np.zeros((4,4)),slope=np.zeros(6),intercept=np.zeros(4),
               quantile=np.ones(4),center=np.zeros((4,6)),norm=np.ones((4,6)))
    with torch.no_grad():
        check = forward(rows[:32]).numpy()
        pred = spin.rnn(net,spin.physical(s,p),o)
        np.testing.assert_allclose(check,pred[rows[:32]],atol=5.e-5,rtol=0.)
    return net,dict(seed=SEED,epochs=EPOCHS,loss=epoch_loss,windows=len(rows),
                    endpoints=int(fit.sum()),class_counts=np.bincount(code[valid.bool()].numpy()).tolist())


def choose(terms,q,actual,tune,calib):
    """Minimax mean error across the previous two releases, with the parent as fallback."""
    grid = np.array(list(product((0.,-.25,-.1,.1,.25,.5,1.),(0.,-.25,-.1,.1,.25,.5,1.),
                                 (0.,-.1,.025,.05,.1,.25),(0.,-.5,.25,.5,1.))))
    grid = grid[abs(grid[:,:3]).sum(1)<=1.]
    result = []
    for k in range(4):
        scores = []
        for valid in (tune,calib):
            used = valid[:,k]
            delta = np.clip(terms[used,k]@grid.T,-30.,30.)
            err = distance(spin.rotate(q[used,k,None],np.radians(delta)),actual[used,k,None])
            scores.append(err.mean(0)-err[:,0].mean())
        worst = np.maximum(*scores)
        selected = int(np.argmin(worst))
        result.append(grid[selected])
    return np.array(result)


def train(s,o,p,profile,groups):
    fit,tune,calib = groups.values()
    true = s['actual']
    err = distance(p['quaternion'],true)
    angles = np.degrees(spin.wrap(spin.yaw(true)-spin.yaw(p['quaternion'])))
    net,history = fit_network(s,o,p,profile,angles,err,fit)
    def apply():
        return spin.predict(net,s,o,parent=p)
    z = apply()
    logits = z['raw'][tune,:3]
    index = labels(profile)[tune]
    def likelihood(t):
        return np.mean(np.logaddexp.reduce(logits/t,axis=1)-logits[np.arange(len(index)),index]/t)
    net['temperature'] = np.asarray(min((.65,.8,1.,1.25,1.5,2.),key=likelihood))
    net['gain'] = choose(apply()['terms'],p['quaternion'],true,tune,calib)
    z = apply()
    after = distance(z['quaternion'],true)
    inputs = spin.risk_features(p,z['raw'],z['sigma'])
    net['center'],net['norm'],net['slope'],net['intercept'],before = calibrate(
        inputs,after>spin.TAIL,tune,calib)
    pooled = calibration({k:s[k][calib] for k in ('layout','horizon')},after[calib]/z['scale'][calib])
    net['quantile'] = np.asarray([r['quantile'] for r in pooled])
    z = apply()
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
            mass = z['angular_mass'][j,k]
            peak = (mass*z['angular_peak'][j,k]).sum(-1)
            obs = profile[j,k,4]
            result.append(dict(v131=metric(err,p),v135=metric(after,z),
                               signed_correct=int((mass.argmax(-1)==labels(profile)[j,k]).sum()),
                               peak_mae=float(abs(peak-obs).mean()),
                               prior_peak_mae=float(abs(p['angular'][j,k,4,0,2]-obs).mean())))
        return result
    return net,dict(training=history,gain=net['gain'].tolist(),slope=net['slope'].tolist(),
                    temperature=float(net['temperature']),tune_log_odds=before.tolist(),
                    log_odds=net['intercept'].tolist(),radius=pooled,parent=digest(spin.PARENT),
                    archive=digest(DIR/'calibration.npz'),scores={label:scores(mask) for label,mask in groups.items()})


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
        compare(dict(**receipt,weights=digest(path)),read(report),'V135 learning')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    main(**vars(cli.parse_args()))
