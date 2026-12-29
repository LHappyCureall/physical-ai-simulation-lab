"""Fit recurrent specialists on completed episodes. Hold out V120 for radius calibration."""
from argparse import ArgumentParser
from itertools import product

import numpy as np
import torch
from torch import nn

from finale_lab.spin_fit import adjust,calibration,distance,INPUTS
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import spin
from .spin_windows import DIR,join,masks

SEED = 123085
EPOCHS = 32


def records():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'calibration.npz')!=read(DIR/'calibration.json')['archive']:
        raise ValueError('Changed calibration inputs')
    with np.load(DIR/'calibration.npz',allow_pickle=False) as z:
        data = join(z)
    parent = spin.prior.load()
    chunks = [spin.signals(parent['prior']['prior']['prior'],*(data[k][i:i+256] for k in INPUTS))
              for i in range(0,len(data['h']),256)]
    s = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    s['actual'] = data['actual'][:,:,0,3:]
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    ok = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None] & ok for k,v in masks(data).items()}
    o = spin.observe(*(data[k] for k in spin.PAST),data['props'])
    return s,o,data,groups


def replay(errors,tilt,valid):
    """Replay entire sequences, preserving the approach to an extreme event."""
    top = np.max(np.where(valid,errors,0.),axis=1)
    wobble = np.max(np.where(valid[...,None],tilt,0.),axis=(1,2))
    return 1+3*(top>30.)+3*(top>60.)+4*(wobble>=5.)


def ordinal_labels(tilt):
    return (tilt[...,None]>=spin.LEVELS).astype(float)


def network(x,angles,error,tilt,train,mine):
    torch.manual_seed(SEED)
    mean,std = x[train].mean(0),x[train].std(0).clip(.08)
    x = np.clip((x-mean)/std,-4.,4.)
    rows = np.flatnonzero(train[:,0])
    repeat = replay(error,tilt,train) if mine else np.ones(len(train),int)
    batch = np.repeat(rows,repeat[rows])
    net = nn.RNN(x.shape[-1],spin.WIDTH,batch_first=True)
    heads = nn.Linear(spin.WIDTH,13)
    with torch.no_grad():
        heads.bias[3:] = -2.
    inputs = torch.tensor(x,dtype=torch.float32)
    delta = spin.wrap(angles-spin.prior.lag(angles))
    target = np.concatenate((angles[...,None]/.15,delta[...,None]/.15,
                           (error>30.)[...,None],ordinal_labels(tilt).reshape(*error.shape,9)),axis=-1)
    y = torch.tensor(target,dtype=torch.float32)
    mask = torch.tensor(train,dtype=torch.float32)
    inv = torch.tensor(1./repeat,dtype=torch.float32)
    params = [*net.parameters(),*heads.parameters()]
    opt = torch.optim.AdamW(params,lr=.003,weight_decay=.04)
    pos = torch.tensor([3.]+[16.]*9)
    history = []
    for epoch in range(EPOCHS):
        total = 0.
        for idx in torch.randperm(len(batch)).split(192):
            i = batch[idx.numpy()]
            pred = heads(net(inputs[i])[0])
            t = y[i]
            # Importance correction on the normal and incremental heads only.
            residual = pred[:,:,:3]-t[:,:,[0,0,1]]
            l = torch.sqrt(.25+residual.square())-.5
            base = .5*(l[:,:,0]+l[:,:,2])*inv[i,None]
            events = nn.functional.binary_cross_entropy_with_logits(
                pred[:,:,3:],t[:,:,2:],pos_weight=pos,reduction='none')
            joint = base+.7*l[:,:,1]+.3*events[:,:,0]+.4*events[:,:,1:].sum(-1)
            loss = (joint*mask[i]).sum()/mask[i].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,2.)
            opt.step()
            total += float(loss.detach())*len(i)
        history.append(total/len(batch))
    a,b,c,d,w,q = [p.detach().numpy().astype(float) for p in params]
    # Conditional bin means of tilt, shrunk toward an interior point for empty bins.
    labels = tilt[train].ravel()
    edges = np.r_[0.,spin.LEVELS,181.]
    means = []
    for lo,hi,default in zip(edges[:-1],edges[1:],(.001,10.,30.,85.),strict=True):
        sel = labels[(labels>=lo)&(labels<hi)]
        means.append((sel.sum()+default)/(1.+len(sel)))
    result = dict(mean=mean,scale=std,input=a.T,memory=b.T,bias=c+d,out=w.T,offset=q,
        angles=np.array(means),gain=np.zeros((4,3)),tilt_bias=np.zeros(3),gate_bias=np.array(-1.1),
        temp=np.ones(4),bias_p=np.zeros(4),quantile=np.ones(4),mix=np.zeros(4))
    fit = spin.recurrent(result,x*std+mean)
    with torch.no_grad():
        check = heads(net(inputs[:32])[0]).numpy()
    np.testing.assert_allclose(fit[:32],check,atol=3.e-5,rtol=0.)
    return result,dict(epochs=EPOCHS,loss=history,sequences=len(rows),
                       replayed=len(batch)-len(rows),examples=int(train.sum()),
                       tail_30=int((error[train]>30.).sum()),tail_60=int((error[train]>60.).sum()),
                       tilt_counts=ordinal_labels(tilt[train]).sum((0,1)).astype(int).tolist())


def offsets(raw,measure):
    """Match smoothed exceedance counts, pooling across bodies for rare events."""
    want = (measure.sum(0)+.5)/(len(measure)+1)
    lo,hi = np.full(3,-25.),np.full(3,25.)
    for _ in range(60):
        mid = .5*(lo+hi)
        high = spin.sigmoid(raw+mid).mean(0)>want
        lo,hi = np.where(high,lo,mid),np.where(high,mid,hi)
    return .5*(lo+hi)


def choose(q,terms,true,tune):
    grid = np.array(list(product((0.,.25,.5,1.),(0.,.25,.5,1.),(0.,.25,.5,1.))))
    gains,logs = [],[]
    for k in range(4):
        use = tune[:,k]
        delta = (terms[use,k]@grid.T).clip(-.60,.60)
        y = distance(spin.rotate(q[use,k,None],delta),true[use,k,None])
        metric = y.mean(0)+.8*np.maximum(y-30.,0.).mean(0)+.05*np.percentile(y,95,axis=0)
        ok = y.mean(0)<=y[:,0].mean()+1.e-7
        idx = int(np.argmin(np.where(ok,metric,np.inf)))
        gains.append(grid[idx])
        logs.append(dict(gain=grid[idx].tolist(),original=float(metric[0]),selected=float(metric[idx])))
    return np.array(gains),logs


def fit(s,o,data,groups,p,mine):
    train,tune,calib = groups.values()
    true = s['actual']
    old = distance(p['quaternion'],true)
    response = spin.wrap(spin.yaw(true)-spin.yaw(p['quaternion']))
    net,history = network(spin.features(s,p),response,old,data['peak_tilt'],train,mine)
    y = spin.predict(net,s,o,parent=p)
    net['gain'],choice = choose(p['quaternion'],y['terms'],true,tune)
    net['tilt_bias'] = offsets(y['raw'][tune,4:].reshape(-1,3),
                               ordinal_labels(data['peak_tilt'][tune]).reshape(-1,3))
    z = spin.predict(net,s,o,parent=p)
    error = distance(z['quaternion'],true)
    tail = (error>spin.TAIL).astype(float)
    raw = z['raw'][...,3]
    net['temp'],net['bias_p'] = adjust(raw,tail,tune)
    estimate = spin.sigmoid(raw*net['temp']+net['bias_p'])
    grid = np.arange(5)*.25
    for j in range(4):
        use = tune[:,j]
        values = estimate[use,j,None]*grid+p['prob'][use,j,None]*(1.-grid)
        net['mix'][j] = grid[((values-tail[use,j,None])**2).mean(0).argmin()]
    cal = calibration({k:s[k][calib] for k in ('layout','horizon')},error[calib]/z['scale'][calib])
    net['quantile'] = np.array([row['quantile'] for row in cal])
    z = spin.predict(net,s,o,parent=p)
    def scores(mask):
        result = []
        for k in range(4):
            use = mask & (s['horizon']==k)
            before,after = old[use],error[use]
            radius = z['radius'][use]
            target = data['peak_tilt'][use]
            hit = ordinal_labels(target)
            probs = z['tilt_prob'][use]
            result.append(dict(windows=len(after),v119_deg=float(before.mean()),v123_deg=float(after.mean()),
                v119_tail=int((before>spin.TAIL).sum()),v123_tail=int((after>spin.TAIL).sum()),
                risk_brier=float(np.mean((z['prob'][use]-tail[use])**2)),
                mean_radius=float(radius.mean()),coverage=float((after<=radius).mean()),
                tilt_events=hit.sum((0,1)).tolist(),expected_events=probs.sum((0,1)).tolist(),
                tilt_brier=((hit-probs)**2).mean((0,1)).tolist(),
                tilt_mae=float(abs(z['tilt'][use]-target).mean())))
        return result
    return net,dict(history=history,seed=SEED,oversampling=mine,choices=choice,
                    probability_mix=net['mix'].tolist(),calibration=cal,
                    scores={tag:scores(mask) for tag,mask in groups.items()},
                    parent=digest(spin.PARENT),archive=digest(DIR/'calibration.npz'),
                    historical=digest(spin.prior.DIR/'windows.npz'))


def train(publish=False,dry=False):
    if publish and dry:
        raise ValueError('Choose one mode')
    files = [('weights.npz','fit.json',True),('uniform.npz','uniform.json',False)]
    if publish and any((DIR/path).exists() for pair in files for path in pair[:2]):
        raise FileExistsError('V123 model already exists')
    s,o,data,groups = records()
    prior = spin.prior.predict(spin.prior.load(),s,o)
    for path,meta,mine in files:
        dst,log = DIR/path,DIR/meta
        net,result = fit(s,o,data,groups,prior,mine)
        print(path,result['history']['replayed'],result['choices'],result['probability_mix'],flush=True)
        print(result['scores']['calibration'][-1],flush=True)
        if publish:
            np.savez_compressed(dst,**net,parent=result['parent'])
            save(log,dict(**result,weights=digest(dst)))
        elif not dry:
            with np.load(dst,allow_pickle=False) as z:
                if str(z['parent'])!=result['parent']:
                    raise ValueError('V119 parent mismatch')
                for k,v in net.items():
                    np.testing.assert_allclose(v,z[k],atol=1.e-7,rtol=0.)
            compare(dict(**result,weights=digest(dst)),read(log),'V123 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    train(**vars(cli.parse_args()))
