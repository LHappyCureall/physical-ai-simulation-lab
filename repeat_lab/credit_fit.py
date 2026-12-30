"""V148. Offline SARSA(lambda) residual and a matched, tail-sensitive policy gradient."""
from argparse import ArgumentParser
from hashlib import sha256

import numpy as np

from brake_lab import utility, utility_data as data, branches
from object_lab.observations import digest
from object_lab.score import save
from phase_lab import contact_data as archive, safe
from pose_lab.audit import compare, read
from . import credit

REPORT = credit.ROOT/'fit.json'
GAMMA = .95
TRACE = .8
RIDGE = 18.
DUAL = float(safe.load()['dual'])


def backup(miss,peak,baseline):
    """Forward-view lambda returns under the recorded continuation policy.

    Peak spans the full trace, including any withdrawal after the last executed
    contact. A later stop therefore cannot erase a violation.
    """
    if not 1<=len(baseline)<=4 or not np.isfinite([*baseline,miss,peak]).all():
        raise ValueError('Invalid branch return')
    y = np.empty(len(baseline))
    y[-1] = (float(miss<=10. and peak<=20.)-.5*min(miss/50.,1.)-.02
             -DUAL*float(peak>20.))
    for j in range(len(y)-2,-1,-1):
        y[j] = -.02+GAMMA*((1.-TRACE)*baseline[j+1]+TRACE*y[j+1])
    return y


def decision(z,log,k,h,origin):
    a = z['actions'][k]
    p = log['plans'][k]
    if not np.array_equal(p['commands'][0],a):
        raise ValueError('Plan differs from its executed contact')
    candidate = dict(body=p['horizon']['body'],commands=[a],path=[p['predicted'][0]])
    return safe.features(z['observed'][k],origin,z['goal'],5-len(h),
                         p['estimated_friction'],p['estimated_mass'],h,[candidate])[0]


def trajectory(x,miss,peak,prior):
    rows = utility.values(prior,x)
    q = np.array([r['gain']-DUAL*r['prob'] for r in rows])
    return dict(x=x,baseline=q,returns=backup(miss,peak,q),
                success=bool(miss<=10. and peak<=20.),breach=bool(peak>20.))


def records(prior):
    """One partition per physical layout, with every branch and suffix kept together."""
    inputs = {}
    def track(path):
        inputs[path.relative_to(archive.ARCHIVE).as_posix()] = digest(path)
        return path
    groups = data.forks(read(track(data.REPORT)))
    forks,others = [],[]
    for g in groups:
        key = g['key']
        source = int(key.split('/')[-1])
        old,orig,_ = branches.source(g['split'],source)
        prefix = (old['observed'][0],old['actions'][0],old['observed'][1],orig['hand_impulse_Ns'][0])
        triple = []
        for i,name in enumerate(data.ACTIONS):
            stem = branches.ROOT/g['split']/f"{name}-{g['case']:03d}"
            z,log = archive.read_trace(stem,track)
            x = [decision(z,log,j,[prefix]+archive.history(z,j),prefix[0]) for j in range(len(z['actions']))]
            np.testing.assert_allclose(x[0],g['x'][i],rtol=0.,atol=1.e-9)
            outcome = g['outcomes'][i]
            triple.append(trajectory(np.stack(x),outcome['miss_mm'],outcome['peak_mm'],prior))
        forks.append(dict(key=key,holdout=g['holdout'],branches=triple))
    for split in archive.FAMILIES:
        folder = archive.ARCHIVE/'brake/paired'/split
        meta = read(track(folder/'manifest.json'))
        if (meta['block']!='paired' or meta['split']!=split or
                (folder/'complete.txt').read_text().strip()!='OK'):
            raise ValueError('Wrong archived panel')
        for name in meta['recordings']:
            z,log = archive.read_trace(folder/name,track)
            key = f"brake/paired/{split}/{log['case']:03d}"
            xy = z['state'][:,:,:2].astype(float)
            miss = float(np.linalg.norm(xy[-1,0]-z['goal'])*1000.)
            drift = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=2).max(1)*1000.
            if len(z['actions'])<2 or drift[:z['ticks'][1]+1].max()>20.:
                continue
            x = [decision(z,log,k,archive.history(z,k),z['observed'][0]) for k in range(1,len(z['actions']))]
            row = trajectory(np.stack(x),miss,float(drift.max()),prior)
            others.append(dict(key=key,holdout=archive.partition(key)!='train',branches=[row]))
    return forks,others,inputs


def objective(w,x,y):
    """Exact matched action gradient with a lower-quartile downside penalty."""
    p = utility.softmax(x@w)
    # A pooled lower-tail CVaR over equally likely physical starts.
    ids = np.argsort(y.ravel(),kind='stable')
    cut = np.searchsorted(np.cumsum(p.ravel()[ids]),.25*len(x))
    threshold = y.ravel()[ids[cut]]
    risk = threshold+4.*np.minimum(y-threshold,0.)
    score = .8*y+.2*risk-.15*np.log(np.maximum(3.*p,1.e-100))
    value = (score*p).sum(1,keepdims=True)
    grad = (x*(p*(score-value))[:,:,None]).sum((0,1))/len(x)-.025*w
    return float(value.mean()-.0125*(w@w)),grad


def solve(train,weight_fork,*,pilot=False):
    """One observation per decision, with a selectable weight for failure replay."""
    lhs = RIDGE*np.eye(credit.N)
    rhs = np.zeros(credit.N)
    for group in train:
        for b in group['branches']:
            keep = ~b['x'][:,27:29].astype(bool).any(1)
            x = credit.design(b['x'])[keep]
            y = (b['returns']-b['baseline'])[keep]
            weight = weight_fork if len(group['branches'])==3 else 1.
            if pilot:
                weight /= max(1,len(x))
            lhs += weight*x.T@x
            rhs += weight*x.T@y
    return np.linalg.solve(lhs,rhs)


def calibrate(train):
    """Shrink the failure residual against out-of-fold ordinary rollouts only."""
    def slot(group):
        return sha256(group['key'].encode()).digest()[0]%5
    results = []
    for weight in (.125,.5,1.,3.):
        actual,predicted = [],[]
        for i in range(5):
            w = solve([g for g in train if slot(g)!=i],weight)
            for g in train:
                if slot(g)!=i or len(g['branches'])!=1:
                    continue
                b = g['branches'][0]
                mask = ~b['x'][:,27:29].astype(bool).any(1)
                actual.extend((b['returns']-b['baseline'])[mask])
                predicted.extend(credit.design(b['x'][mask])@w)
        y,q = np.array(actual),np.array(predicted)
        scale = float(np.clip((y@q)/max(q@q,1.e-12),0.,1.))
        results.append(dict(weight=weight,scale=scale,mse=float(np.mean((y-q*scale)**2)),
                            baseline=float(np.mean(y*y))))
    best = min(results,key=lambda r:r['mse'])
    return solve(train,best['weight'])*best['scale'],results


def train(forks,others):
    train = [r for r in forks+others if not r['holdout']]
    if {r['key'] for r in train}&{r['key'] for r in forks+others if r['holdout']}:
        raise ValueError('A layout appears on both sides of the split')
    critic,folds = calibrate(train)
    triples = [g['branches'] for g in forks if not g['holdout'] and not g['branches'][0]['x'][0,27:29].any()]
    if len(triples)<8:
        raise ValueError('Too few matched target interventions')
    x = np.stack([credit.design(np.stack([b['x'][0] for b in t])) for t in triples])
    y = np.array([[b['returns'][0] for b in t] for t in triples])
    actor = np.zeros(credit.N)
    before = objective(actor,x,y)[0]
    for _ in range(120):
        actor += .45*objective(actor,x,y)[1]
    after = objective(actor,x,y)[0]
    return dict(actor=actor,critic=critic),dict(before=before,after=after,groups=len(triples),folds=folds)


def metrics(groups,net,prior):
    trajectories = [b for g in groups for b in g['branches']]
    x = np.vstack([b['x'] for b in trajectories])
    keep = ~x[:,27:29].astype(bool).any(1)
    labels = np.concatenate([b['returns'] for b in trajectories])[keep]
    q = np.concatenate([b['baseline'] for b in trajectories])[keep]
    v = q+credit.design(x[keep])@net['critic']
    out = dict(layouts=len(set(g['key'] for g in groups)),episodes=len(trajectories),
               decisions=len(x),targets=len(q),multi=sum(len(b['x'])>1 for b in trajectories),
               baseline_mse=float(np.mean((q-labels)**2)),critic_mse=float(np.mean((v-labels)**2)))
    if len(groups[0]['branches'])==3:
        records = []
        for g in groups:
            triple = g['branches']
            rows = credit.values(net,prior,np.stack([b['x'][0] for b in triple]))
            old = int(np.argmin([utility.charge(r,True) for r in rows]))
            new = int(np.argmin([utility.charge(r) for r in rows]))
            records.append(dict(key=g['key'],prior=old,new=new,passes=[b['success'] for b in triple],
                           breach=[b['breach'] for b in triple],steps=[len(b['x']) for b in triple],
                           returns=[float(b['returns'][0]) for b in triple]))
        out['forks'] = records
        for k in ('prior','new'):
            out[k] = dict(passes=sum(r['passes'][r[k]] for r in records),
                          breaches=sum(r['breach'][r[k]] for r in records),
                          shifts=sum(r[k]!=0 for r in records))
    return out


def run(publish=False):
    if publish and (REPORT.exists() or credit.MODEL.exists()):
        raise FileExistsError('Use a fresh V148 policy directory')
    prior = utility.load()
    forks,others,inputs = records(prior)
    net,fit = train(forks,others)
    if publish:
        credit.ROOT.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(credit.MODEL,**net)
    for k,v in net.items():
        np.testing.assert_allclose(v,credit.load()[k],rtol=1.e-8,atol=1.e-9)
    def panel(rows,holdout):
        return metrics([g for g in rows if g['holdout']==holdout],net,prior)
    report = dict(train=panel(others,False),validation=panel(others,True),
                  train_forks=panel(forks,False),holdout=panel(forks,True),
                  gamma=GAMMA,trace=TRACE,ridge=RIDGE,dual=DUAL,fit=fit,
                  inputs=inputs,prior=digest(utility.MODEL),weights=digest(credit.MODEL))
    pilot = solve([g for g in forks+others if not g['holdout']],3.,pilot=True)
    report['pilot'] = metrics([g for g in others if g['holdout']],dict(net,critic=pilot),prior)
    if publish:
        save(REPORT,report)
    else:
        compare(report,read(REPORT),'V148 offline learning')
    print(fit,report['validation'],report['holdout'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
