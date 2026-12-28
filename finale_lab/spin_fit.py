"""V119. Learn three-axis spin and orbital motion. Reserve V116 for calibration."""
from argparse import ArgumentParser

import numpy as np
from scipy.spatial.transform import Rotation
from itertools import product

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from rescue_lab.spin_fit import INPUTS,calibration,classify,errors,ridge,robust,adjust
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
    chunks = [spin.signals(parent['prior']['prior'],*(data[k][i:i+256] for k in INPUTS))
              for i in range(0,len(data['h']),256)]
    s = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    s['actual'] = data['actual'][:,:,0,3:]
    s['horizon'] = np.broadcast_to(np.arange(4),s['nominal'].shape)
    s['layout'] = np.broadcast_to(data['key'][:,None],s['nominal'].shape)
    ok = s['horizon']<data['h'][:,None]
    groups = {k:v[:,None] & ok for k,v in masks(data).items()}
    o = spin.observe(*(data[k] for k in spin.PAST),data['props'])
    return s,o,data,groups


SEED = 119008
EPOCHS = 26


def distance(q,actual):
    dot = np.abs((q*actual).sum(-1))/np.linalg.norm(actual,axis=-1)
    return np.degrees(2.*np.arccos(np.minimum(1.,dot)))


def residual(angle,actual):
    """Principal log of measured rotation times inverse heading in world coordinates."""
    shape = angle.shape
    target = Rotation.from_quat(actual.reshape(-1,4))
    baseline = Rotation.from_euler('z',angle.ravel())
    return (target*baseline.inv()).as_rotvec().reshape(*shape,3)


def backbone(s,data,z,train):
    import torch
    t = torch
    t.manual_seed(SEED)
    x = spin.features(s,z)[train]
    center,scale = x.mean(0),np.maximum(x.std(0),.08)
    source = t.tensor(np.clip((x-center)/scale,-4.,4.),dtype=t.float32)
    values = data['angular'][train].copy()
    values[...,0,2] -= z['curve'][train]
    response = np.arcsinh(values/spin.UNITS).reshape(len(x),108)
    peak = np.log1p(data['peak_tilt'][train]*100.)
    target = t.tensor(np.column_stack((response,peak)),dtype=t.float32)
    # Train both individual trajectories and differences on post-peak intervals.
    model = t.nn.Sequential(t.nn.Linear(x.shape[1],72),t.nn.Tanh(),t.nn.Linear(72,111))
    optimizer = t.optim.AdamW(model.parameters(),lr=.003,weight_decay=.015)
    history = []
    for epoch in range(EPOCHS):
        total = 0.
        for i in t.randperm(len(source)).split(384):
            delta = model(source[i])-target[i]
            trace = delta[:,:108].view(-1,9,4,3)
            primary = trace[:,:,:,2]
            post = t.diff(trace[:,[4,5,6,8]],dim=1)
            def loss(e):
                return (t.sqrt(1.+e*e)-1.).mean()
            value = (loss(trace)+loss(primary)+.6*loss(post)+.3*loss(delta[:,108:]))
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
            total += float(value.detach())*len(i)
        history.append(total/len(source))
    a,b,c,d = [v.detach().numpy().astype(float) for v in model.parameters()]
    net = dict(center=center,scale_x=scale,hidden=a.T,bias=b,projection=c.T,intercept=d)
    return net,history


def choose(net,s,z,terms,tilt,tune):
    grid = np.asarray(list(product((0.,.25,.5,1.,1.5),(0.,.25,.5,1.,1.5),(0.,-.10,.10,.25,.5))))
    scores,choices = [],[]
    for k in range(4):
        use = tune[:,k]
        nominal = (s['nominal']+z['shift'])[use,k,None]
        shape = (len(nominal),len(grid),2)
        q,_ = spin.apply_terms(nominal,terms[use,k,None],np.broadcast_to(tilt[use,k,None],shape),grid)
        y = distance(q,s['actual'][use,k,None,:])
        score = y.mean(0)+.8*np.maximum(y-spin.TAIL,0.).mean(0)+.05*np.percentile(y,95,axis=0)
        i = int(score.argmin())
        scores.append(score.tolist())
        choices.append(dict(gain=grid[i].tolist(),score=float(score[i]),zero_yaw=float(score[0])))
    net['gain'] = np.asarray([q['gain'] for q in choices])
    return dict(choice=choices,grid=grid.tolist(),scores_by_horizon=scores)


def fit(s,o,data,groups,z,backbone,transport):
    train,tune,calib = groups.values()
    nominal = s['nominal']+z['shift']
    old = errors(nominal,s['actual'])
    r = residual(nominal,s['actual'])
    inc = spin.wrap(r[...,2]-spin.lag(r[...,2]))
    net = dict(**backbone,transport=np.array(int(transport)))
    d = spin.dynamics(net,s,z)
    raw = spin.design(net,s,z,d)[0][train]
    # The same severe cases as V115, downweighted smoothly as residuals grow.
    weights = 1.+2.*(old[train]>spin.TAIL)+2.*(old[train]>2.*spin.TAIL)
    # Endpoint tilts on the table are small. Protect against isolated overturns.
    xy = ridge(raw,np.clip(r[train,:2],-.0005,.0005),np.ones(len(raw)),900.)
    net['correction'] = np.column_stack((xy,robust(raw,r[train,2],weights,240.),
                                        robust(raw,inc[train],weights,240.)))
    result = choose(net,s,z,*spin.terms(net,s,z,d),tune)
    p = spin.predict(net,s,o,training=True,parent=z)
    y = distance(p['quaternion'],s['actual'])
    tail = (y>spin.TAIL).astype(float)
    risk = p['risk']
    net['classify'] = classify(risk[train],tail[train])
    net['scale'] = ridge(risk[train],np.log1p(y[train]),np.ones(int(train.sum())),70.)
    net['temperature'],net['offset'] = adjust(risk@net['classify'],tail,tune)
    scale = np.exp(np.clip(risk@net['scale'],0.,4.))
    rows = calibration({k:s[k][calib] for k in ('layout','horizon')},y[calib]/scale[calib])
    net['quantile'] = np.array([row['quantile'] for row in rows])
    p = spin.predict(net,s,o,parent=z)
    def score(mask):
        out = []
        for k in range(4):
            sel = mask & (s['horizon']==k)
            baseline,new = old[sel],y[sel]
            prob,radius = p['prob'][sel],p['radius'][sel]
            angular = data['angular'][sel]
            tilt = data['peak_tilt'][sel]
            delta = np.sqrt(np.mean((angular-p['angular'][sel])**2,axis=(0,1)))
            out.append(dict(windows=len(new),v115_deg=float(baseline.mean()),v119_deg=float(new.mean()),
                v115_p95=float(np.percentile(baseline,95)),v119_p95=float(np.percentile(new,95)),
                v115_tail=int((baseline>spin.TAIL).sum()),v119_tail=int((new>spin.TAIL).sum()),
                radius_deg=float(radius.mean()),coverage=float((new<=radius).mean()),
                brier=float(np.mean((prob-tail[sel])**2)),expected_tail=float(prob.sum()),
                profile_rmse=delta.tolist(),zero_rmse=np.sqrt((angular**2).mean((0,1))).tolist(),
                peak_tilt_mae=np.abs(p['tilt'][sel]-tilt).mean(0).tolist(),
                peak_tilt_above_10=(tilt>10.).sum(0).tolist()))
        return out
    result.update(scores={k:score(v) for k,v in groups.items()},calibration=rows,
                  parent=digest(spin.PARENT),inputs=digest(DIR/'windows.npz'),
                  tail_threshold_deg=spin.TAIL,alpha=spin.ALPHA,seed=SEED,transport=transport,
                  replay=dict(unique=int(train.sum()),effective=int(weights.sum()),
                              over_30=int((old[train]>spin.TAIL).sum()),
                              over_60=int((old[train]>2.*spin.TAIL).sum())))
    return net,result


def train(publish=False):
    files = [('weights.npz','fit.json',True),('direct.npz','direct.json',False)]
    if publish and any((DIR/path).exists() for pair in files for path in pair[:2]):
        raise FileExistsError('V119 model files already exist')
    s,o,data,groups = records()
    parent = spin.prior.load()
    z = spin.prior.predict(parent,s,o)
    trained,loss = backbone(s,data,z,groups['fit'])
    for path,meta,transport in files:
        dst,log = DIR/path,DIR/meta
        net,result = fit(s,o,data,groups,z,trained,transport)
        result.update(loss=loss)
        print(result['replay'],result['choice'],result['scores']['calibration'][-1],flush=True)
        if publish:
            np.savez_compressed(dst,**net,parent=result['parent'])
            save(log,dict(**result,weights=digest(dst)))
        else:
            with np.load(dst,allow_pickle=False) as zc:
                if str(zc['parent'])!=result['parent']:
                    raise ValueError('V115 parent mismatch')
                for k,v in net.items():
                    np.testing.assert_allclose(v,zc[k],atol=1.e-7,rtol=0.)
            compare(dict(**result,weights=digest(dst)),read(log),'V119 training')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
