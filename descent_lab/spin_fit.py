"""V127. Train three conditional yaw experts and calibrate with separate physical layouts."""
from argparse import ArgumentParser
from itertools import product

import numpy as np
import torch
from torch import nn

from finale_lab.spin_fit import adjust,calibration,distance,INPUTS
from guard_lab.spin_fit import offsets,ordinal_labels,replay
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import spin
from .spin_windows import DIR,join,masks

SEED = 127085
EPOCHS = 48


def records():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'calibration.npz')!=read(DIR/'calibration.json')['archive']:
        raise ValueError('Changed V124 archive')
    with np.load(DIR/'calibration.npz',allow_pickle=False) as z:
        data = join(z)
    parent = spin.prior.load()
    chunks = [spin.signals(parent['prior']['prior']['prior']['prior'],
                           *(data[k][i:i+256] for k in INPUTS))
              for i in range(0,len(data['h']),256)]
    s = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    s['actual'] = data['actual'][:,:,0,3:]
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    ok = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None] & ok for k,v in masks(data).items()}
    o = spin.observe(*(data[k] for k in spin.PAST),data['props'])
    return s,o,data,groups


def classify(angle):
    return np.where(angle < -spin.CENTER,0,np.where(angle > spin.CENTER,2,1))


def decode(y):
    low,mid,high = y[...,3:6].unbind(-1)
    turn = torch.stack((-spin.CENTER-175.*torch.sigmoid(low),spin.CENTER*torch.tanh(mid),
                        spin.CENTER+175.*torch.sigmoid(high)),-1)
    width = .25+torch.exp(torch.clamp(y[...,6:9],-3.,4.))
    return turn,width


def network(x,angles,error,tilt,train):
    torch.manual_seed(SEED)
    mean,std = x[train].mean(0),x[train].std(0).clip(.08)
    inputs = torch.tensor(np.clip((x-mean)/std,-4.,4.),dtype=torch.float32)
    rows = np.flatnonzero(train[:,0])
    repeat = replay(error,tilt,train)
    batch = np.repeat(rows,repeat[rows])
    net = nn.RNN(x.shape[-1],spin.WIDTH,batch_first=True)
    heads = nn.Linear(spin.WIDTH,18)
    with torch.no_grad():
        heads.bias[:] = torch.tensor([-.5,.5,-.5,-2.9,0.,-2.9,2.,.2,2.]+[-3.]*9)
    label = torch.tensor(classify(angles),dtype=torch.long)
    truth = torch.tensor(angles,dtype=torch.float32)
    wobble = torch.tensor(ordinal_labels(tilt).reshape(*angles.shape,9),dtype=torch.float32)
    mask = torch.tensor(train,dtype=torch.float32)
    inv = torch.tensor(1./repeat,dtype=torch.float32)
    params = [*net.parameters(),*heads.parameters()]
    opt = torch.optim.AdamW(params,lr=.002,weight_decay=.035)
    history = []
    for epoch in range(EPOCHS):
        total = 0.
        for idx in torch.randperm(len(batch)).split(192):
            i = batch[idx.numpy()]
            pred = heads(net(inputs[i])[0])
            mode = label[i]
            prob = nn.functional.cross_entropy(pred[...,:3].transpose(1,2),mode,reduction='none')
            turn,width = decode(pred)
            delta = (turn-truth[i,...,None]).abs()
            nll = (delta/width+torch.log(2.*width)).gather(-1,mode[...,None]).squeeze(-1)
            events = nn.functional.binary_cross_entropy_with_logits(
                pred[...,9:],wobble[i],pos_weight=torch.tensor(12.),reduction='none')
            joint = (prob+.65*nll)*inv[i,None]+.30*events.sum(-1)
            loss = (joint*mask[i]).sum()/mask[i].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,2.)
            opt.step()
            total += float(loss.detach())*len(i)
        history.append(total/len(batch))
    a,b,c,d,w,q = [p.detach().numpy().astype(float) for p in params]
    labels = tilt[train].ravel()
    edges = np.r_[0.,spin.LEVELS,181.]
    means = []
    for lo,hi,default in zip(edges[:-1],edges[1:],(.001,10.,30.,85.),strict=True):
        sel = labels[(labels>=lo)&(labels<hi)]
        means.append((sel.sum()+default)/(1.+len(sel)))
    model = dict(mean=mean,scale=std,input=a.T,memory=b.T,bias=c+d,out=w.T,offset=q,
        angles=np.array(means),gain=np.zeros((4,3)),tilt_bias=np.zeros(3),tilt_blend=np.ones(3),
        slope=np.ones(4),tail_bias=np.zeros(4),quantile=np.ones(4),blend=np.ones(4),temperature=np.ones(4))
    raw = spin.recurrent(model,x[:32])
    with torch.no_grad():
        check = heads(net(inputs[:32])[0])
        np.testing.assert_allclose(raw,check.numpy(),atol=5.e-5,rtol=0.)
        for f,g in zip(spin.mixture(raw,model['temperature'])[1:3],decode(check),strict=True):
            np.testing.assert_allclose(f,g.numpy(),atol=.0002,rtol=0.)
    return model,dict(epochs=EPOCHS,loss=history,sequences=len(rows),
                      replayed=len(batch)-len(rows),examples=int(train.sum()),
                      classes=np.bincount(label[train].numpy(),minlength=3).tolist(),
                      tail_30=int((error[train]>30.).sum()),tail_60=int((error[train]>60.).sum()),
                      tilt_counts=ordinal_labels(tilt[train]).sum((0,1)).astype(int).tolist())


def temperature(raw,labels,tune):
    """Pick a regularized temperature for the three mutually exclusive yaw regimes."""
    grid = np.array([.75,.9,1.,1.1,1.25,1.5,2.,3.])
    out = []
    for k in range(4):
        ok = tune[:,k]
        logits = raw[ok,k,:3,None]/grid
        lp = logits-np.logaddexp.reduce(logits,1,keepdims=True)
        cost = -lp[np.arange(ok.sum()),labels[ok,k]].sum(0)+np.log(grid)**2
        out.append(grid[cost.argmin()])
    return np.array(out)


def choose(q,terms,true,tune):
    grid = np.array(list(product((0.,.25,.5,1.),(0.,.25,.5,1.),(0.,.25,.5,1.))))
    gains,logs = [],[]
    for k in range(4):
        use = tune[:,k]
        delta = (terms[use,k]@grid.T).clip(-30.,30.)
        y = distance(spin.rotate(q[use,k,None],np.radians(delta)),true[use,k,None])
        metric = y.mean(0)+.5*np.maximum(y-30.,0.).mean(0)+.03*np.percentile(y,95,axis=0)
        ok = y.mean(0)<=y[:,0].mean()+1.e-7
        idx = int(np.argmin(np.where(ok,metric,np.inf)))
        gains.append(grid[idx])
        logs.append(dict(gain=grid[idx].tolist(),original=float(metric[0]),selected=float(metric[idx])))
    return np.array(gains),logs


def calibrate_tilt(old,new,positive):
    """Shrink toward V123 when there are only a few independent tipping events.

    A shared mixing weight preserves nesting across all thresholds. A Beta(1.5,2.5)
    prior discourages spurious certainty about the superior source. Ordinal labels
    and overlapping windows are correlated, so this is a penalized composite loss.
    """
    grid = np.linspace(.01,.99,99)
    def objective(a):
        q = np.clip(old*(1.-a)+new*a,1.e-9,1.-1.e-9)
        loss = -(positive*np.log(q)+(1.-positive)*np.log1p(-q)).sum()/3.
        return loss-.5*np.log(a)-1.5*np.log1p(-a)
    optimum = grid[np.argmin([objective(a) for a in grid])]
    return np.full(3,optimum)


def fit(s,o,data,groups,p):
    train,tune,calib = groups.values()
    true = s['actual']
    old = distance(p['quaternion'],true)
    response = np.degrees(spin.wrap(spin.yaw(true)-spin.yaw(p['quaternion'])))
    labels = classify(response)
    net,history = network(spin.features(s,p),response,old,data['peak_tilt'],train)
    def apply():
        return spin.predict(net,s,o,parent=p)
    raw = apply()['raw']
    net['temperature'] = temperature(raw,labels,tune)
    y = apply()
    net['gain'],choice = choose(p['quaternion'],y['terms'],true,tune)
    positive = ordinal_labels(data['peak_tilt'][tune]).reshape(-1,3)
    net['tilt_bias'] = offsets(raw[tune,9:].reshape(-1,3),positive)
    z = apply()
    grid = np.arange(5)*.25
    net['tilt_blend'] = calibrate_tilt(p['tilt_prob'][tune],z['tilt_prob'][tune],
                                       ordinal_labels(data['peak_tilt'][tune]))
    error = distance(z['quaternion'],true)
    tail = (error>spin.TAIL).astype(float)
    net['slope'],net['tail_bias'] = adjust(z['tail_logit'],tail,tune)
    estimate = apply()['prob']
    for j in range(4):
        use = tune[:,j]
        values = estimate[use,j,None]*grid+p['prob'][use,j,None]*(1.-grid)
        net['blend'][j] = grid[((values-tail[use,j,None])**2).mean(0).argmin()]
    cal = calibration({k:s[k][calib] for k in ('layout','horizon')},error[calib]/z['scale'][calib])
    net['quantile'] = np.array([row['quantile'] for row in cal])
    z = apply()
    def scores(mask):
        result = []
        for k in range(4):
            use = mask & (s['horizon']==k)
            before,after = old[use],error[use]
            radius = z['radius'][use]
            target = data['peak_tilt'][use]
            hit = ordinal_labels(target)
            probs = z['tilt_prob'][use]
            result.append(dict(windows=len(after),v123_deg=float(before.mean()),v127_deg=float(after.mean()),
                v123_tail=int((before>spin.TAIL).sum()),v127_tail=int((after>spin.TAIL).sum()),
                modes=np.bincount(labels[use],minlength=3).tolist(),
                mode_brier=float(np.mean(np.sum((z['mass'][use]-np.eye(3)[labels[use]])**2,-1))),
                risk_brier=float(np.mean((z['prob'][use]-tail[use])**2)),
                mean_radius=float(radius.mean()),coverage=float((after<=radius).mean()),
                tilt_events=hit.sum((0,1)).tolist(),expected_events=probs.sum((0,1)).tolist(),
                tilt_brier=((hit-probs)**2).mean((0,1)).tolist(),
                tilt_mae=float(abs(z['tilt'][use]-target).mean())))
        return result
    return net,dict(history=history,seed=SEED,choices=choice,
                    temperature=net['temperature'].tolist(),tilt_blend=net['tilt_blend'].tolist(),
                    probability_mix=net['blend'].tolist(),calibration=cal,
                    scores={tag:scores(mask) for tag,mask in groups.items()},
                    parent=digest(spin.PARENT),archive=digest(DIR/'calibration.npz'),
                    historical=digest(spin.prior.DIR/'calibration.npz'))


def train(publish=False,dry=False):
    if publish and dry:
        raise ValueError('Choose one mode')
    dst,log = DIR/'weights.npz',DIR/'fit.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError('V127 model already exists')
    s,o,data,groups = records()
    prior = spin.prior.predict(spin.prior.load(),s,o)
    net,result = fit(s,o,data,groups,prior)
    print(result['history']['replayed'],result['choices'],result['probability_mix'],flush=True)
    print(result['scores']['calibration'][-1],result['tilt_blend'],flush=True)
    if publish:
        np.savez_compressed(dst,**net,parent=result['parent'])
        save(log,dict(**result,weights=digest(dst)))
    elif not dry:
        with np.load(dst,allow_pickle=False) as z:
            if str(z['parent'])!=result['parent']:
                raise ValueError('V123 parent mismatch')
            for k,v in net.items():
                np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
        compare(dict(**result,weights=digest(dst)),read(log),'V127 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    train(**vars(cli.parse_args()))
