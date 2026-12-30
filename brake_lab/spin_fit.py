"""V142. Learn high-friction responses and conditional angular momentum reversals."""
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

SEED = 142013
EPOCHS = 18


def records():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(DIR/'calibration.npz')!=read(DIR/'calibration.json')['archive']:
        raise ValueError('V142 archive changed')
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


def high_regime(s):
    # Supervision only. The estimator never sees a release or scene identifier.
    return np.array([k.split('/')[1]=='high' for k in s['layout'][:,0]])


def learn_regime(net,state,high,selected):
    x = torch.tensor(spin.normalized(net,state)[selected],dtype=torch.float32)
    y = torch.tensor(high[selected],dtype=torch.float32)
    classifier = nn.Sequential(nn.Linear(spin.CONTEXT,12),nn.Tanh(),nn.Linear(12,1))
    optimizer = torch.optim.AdamW(classifier.parameters(),lr=.003,weight_decay=.05)
    for _ in range(32):
        for i in torch.randperm(len(x)).split(192):
            error = nn.functional.binary_cross_entropy_with_logits(classifier(x[i])[:,0],y[i])
            optimizer.zero_grad()
            error.backward()
            optimizer.step()
    a,b,w,c = [p.detach().numpy().astype(float) for p in classifier.parameters()]
    net.update(sensor=a.T,sensor_bias=b,regime=w[0],regime_bias=np.array(c[0]),
               base_rate=np.asarray(high[selected].mean()))
    return spin.friction(net,spin.normalized(net,state))


def fit_network(s,o,p,profile,angles,errors,fit,high):
    torch.manual_seed(SEED)
    net = {}
    def tensor(x):
        return torch.tensor(x,dtype=torch.float32)
    def norm(x,mask,tag):
        a,b = x[mask].mean(0),x[mask].std(0).clip(.04)
        net[tag+'_center'],net[tag+'_span'] = a,b
        return tensor(np.clip((x-a)/b,-5.,5.))
    state = spin.context(o)
    v = norm(state,fit[:,0],'eye')
    belief = learn_regime(net,state,high,fit[:,0])
    features = spin.physical(s,p,belief)
    x = norm(features,fit,'body')
    rev,flip = spin.reversed_spin(profile),spin.between(profile)
    valid,reverse,change,truth = map(tensor,(fit,rev,flip,angles))
    moment = tensor(spin.recoil(profile,s['inertia']))
    high_y,high_p = tensor(high[:,None]),tensor(belief[:,None])
    severe,width = tensor(errors>spin.TAIL),tensor(np.log1p(errors))
    init = nn.Linear(spin.CONTEXT,spin.WIDTH)
    dynamics = nn.RNN(spin.FEATURES,spin.WIDTH,batch_first=True)
    head = nn.Linear(spin.WIDTH,spin.OUTPUT)
    with torch.no_grad():
        head.bias[0] = -1.
        head.bias[7:] = torch.tensor([-3.,2.])
    params = [*init.parameters(),*dynamics.parameters(),*head.parameters()]
    optimizer = torch.optim.AdamW(params,lr=.002,weight_decay=.06)
    epoch_loss = []
    rows = np.flatnonzero(fit[:,0])
    def forward(i):
        initial = init(v[i]).tanh().unsqueeze(0)
        return head(dynamics(x[i],initial)[0])
    bce = nn.functional.binary_cross_entropy_with_logits
    smooth = nn.functional.smooth_l1_loss
    for _ in range(EPOCHS):
        total = 0.
        for indices in torch.randperm(len(rows)).split(192):
            i = rows[indices.numpy()]
            y = forward(i)
            r,f = y[...,0],y[...,1]
            event = bce(r,reverse[i],reduction='none')
            switch = bce(f,change[i],reduction='none')
            switch[:,0] = 0.
            low,strong = (25.*y[...,2:4].tanh()).unbind(-1)
            mixed = low+(strong-low)*high_p[i]
            labeled = low+(strong-low)*high_y[i]
            opposite = 30.*y[...,4].tanh()
            flip_deg = 18.*y[...,5].tanh()
            direct = 18.*y[...,6].tanh()
            combined = mixed+opposite*r.sigmoid()+flip_deg*f.sigmoid()*torch.tensor([0.,1.,1.,1.])
            def circular(z):
                a = torch.deg2rad(z-truth[i])
                d = torch.rad2deg(torch.atan2(torch.sin(a),torch.cos(a)))
                return torch.sqrt(1.+(d*.2)**2)-1.
            heading = .4*circular(combined)+.25*circular(labeled)+.35*circular(direct)
            profile_error = smooth(opposite*.25,moment[i]*.25,reduction='none')*reverse[i]
            tail = bce(y[...,7],severe[i],reduction='none',pos_weight=torch.tensor(4.))
            scale = smooth(y[...,8],width[i],reduction='none')
            obj = heading+.7*event+.6*switch+.65*profile_error+.4*tail+.3*scale
            weights = valid[i]*(1.+high_y[i])
            loss = (obj*weights).sum()/weights.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,2.)
            optimizer.step()
            total += float(loss.detach())*len(i)
        epoch_loss.append(total/len(rows))
    a,b,e,f,g,h,w,q = [v.detach().numpy().astype(float) for v in params]
    net.update(eye=a.T,eye_bias=b,input=e.T,memory=f.T,bias=g+h,
               readout=w.T,offset=q,temperature=np.ones(2),adjust=np.zeros((4,2)),
               gain=np.zeros((4,6)),slope=np.zeros(6),intercept=np.zeros(4),
               quantile=np.ones(4),center=np.zeros((4,6)),norm=np.ones((4,6)))
    with torch.no_grad():
        check = forward(rows[:32]).numpy()
        pred = spin.prior.recurrent(net,features,state)
        np.testing.assert_allclose(check,pred[rows[:32]],atol=5.e-5,rtol=0.)
    return net,dict(seed=SEED,epochs=EPOCHS,loss=epoch_loss,windows=len(rows),
                    endpoints=int(fit.sum()),reversals=int(rev[fit].sum()),
                    switches=int(flip[fit].sum()),high=int(fit[high].sum()))


def choose(terms,q,actual,fit,tune,calib,high):
    """Discourage regressions in the pooled and high-friction historical panels."""
    grid = np.array(list(product((0.,.1,.25,.5,1.),(0.,.25,.5,1.),(0.,.25,.5,1.),
                                 (0.,-.25,.25,.5,1.),(0.,-.25,.25,.5),(0.,.25,.5,1.))))
    grid = grid[abs(grid).sum(1)<=1.5]
    result = []
    for k in range(4):
        scores = []
        for mask in (fit,tune,calib):
            valid = mask[:,k]
            blocks = []
            for start in range(0,len(grid),48):
                delta = np.clip(terms[valid,k]@grid[start:start+48].T,-35.,35.)
                err = distance(spin.rotate(q[valid,k,None],np.radians(delta)),actual[valid,k,None])
                blocks.append(.65*err.mean(0)+.35*err[high[valid]].mean(0))
            mean = np.concatenate(blocks)
            scores.append(mean-mean[0])
        objective = np.maximum(scores[1],scores[2])+.15*np.maximum(scores[0],0.)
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
    high = high_regime(s)
    rev,flip = spin.reversed_spin(profile),spin.between(profile)
    net,history = fit_network(s,o,p,profile,angles,err,fit,high)
    def apply(**kw):
        return spin.predict(net,s,o,parent=p,**kw)
    raw = apply()['raw']
    for j,labels in enumerate((rev,flip)):
        ok = s['horizon']>=j
        net['temperature'][j],net['adjust'][:,j] = reverse_scale(raw[...,j],labels,tune&ok,calib&ok)
    net['gain'] = choose(apply()['terms'],p['quaternion'],true,fit,tune,calib,high)
    z = apply()
    after = distance(z['quaternion'],true)
    inputs = spin.risk_features(p,z['raw'],z['high_prob'][:,0],z['reverse_prob'],z['switch_prob'])
    net['center'],net['norm'],net['slope'],net['intercept'],before = calibrate(
        inputs,after>spin.TAIL,tune,calib)
    pooled = calibration({k:s[k][calib] for k in ('layout','horizon')},after[calib]/z['scale'][calib])
    net['quantile'] = np.asarray([r['quantile'] for r in pooled])
    z = apply()
    controls = {k:distance(apply(**{k:True})['quaternion'],true) for k in ('no_high','no_flip','no_reverse')}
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
            def label(y,x):
                return dict(observed=int(y.sum()),expected=float(x.sum()),
                            brier=float(np.mean((x-y)**2)))
            result.append(dict(v139=metric(err,p),v142=metric(after,z),
                               regime=label(high[j],z['high_prob'][j,k]),
                               reverse=label(rev[j,k],z['reverse_prob'][j,k]),
                               switch=label(flip[j,k],z['switch_prob'][j,k]) if k else None,
                               controls={name:float(v[j,k].mean()) for name,v in controls.items()}))
        return result
    return net,dict(training=history,gain=net['gain'].tolist(),slope=net['slope'].tolist(),
                    temperature=net['temperature'].tolist(),adjust=net['adjust'].tolist(),
                    tune_log_odds=before.tolist(),log_odds=net['intercept'].tolist(),radius=pooled,
                    parent=digest(spin.PARENT),archive=digest(DIR/'calibration.npz'),
                    high={label:scores(mask&high[:,None]) for label,mask in groups.items()},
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
        compare(dict(**receipt,weights=digest(path)),read(report),'V142 learning')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--dry',action='store_true')
    main(**vars(cli.parse_args()))
