"""V143. Distributional Monte Carlo critic and measured-branch policy gradient."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np
from scipy.optimize import minimize

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from phase_lab import safe
from . import utility as u,utility_data as data

REPORT = u.ROOT/'fit.json'
PENALTY = 14.
KL = .18
DECAY = .035
STEPS = 100
RATE = .45


def labels(y):
    """Project returns to adjacent atoms without mixing breached and clean outcomes."""
    result = np.zeros((len(y),len(u.GAIN)))
    for breach,support in ((True,u.BREACH),(False,u.CLEAN)):
        idx = np.flatnonzero(y[:,1]==breach)
        value = y[idx,0]
        if np.any((value<support[0]-1.e-9)|(value>support[-1]+1.e-9)):
            raise ValueError('Return exceeds support')
        value = np.clip(value,support[0],support[-1])
        r = np.searchsorted(support,value,side='right').clip(1,len(support)-1)
        p = (value-support[r-1])/(support[r]-support[r-1])
        col = r+(0 if breach else len(u.BREACH))
        result[idx,col-1] = 1.-p
        result[idx,col] = p
    if not np.allclose(result.sum(1),1.):
        raise ValueError('Unassigned return')
    return result


def distribution(x,y,prior):
    b = u.basis(x)
    mean = b.mean(0)
    scale = np.maximum(b.std(0),.001)
    z = np.clip((b-mean)/scale,-4.,4.)
    design = np.column_stack((np.ones(len(x)),z))
    target = labels(y)
    penalty = np.full((design.shape[1],1),PENALTY)
    penalty[0] = .01
    def evaluate(flat):
        w = flat.reshape(len(penalty),-1)
        p = u.softmax(design@w)
        loss = .5*(penalty*w*w).sum()-(target*np.log(np.maximum(p,1.e-100))).sum()
        grad = design.T@(p-target)+penalty*w
        return loss,grad.ravel()
    result = minimize(evaluate,np.zeros(design.shape[1]*len(u.GAIN)),jac=True,
                      method='L-BFGS-B',options={'ftol':1.e-12,'maxiter':500})
    if not result.success:
        raise ValueError('Return distribution did not converge')
    w = result.x.reshape(len(penalty),-1)
    return dict(prior=prior,weights=w[1:],bias=w[0],mean=mean,scale=scale)


def objective(w,x,outcome):
    """Exact policy gradient for the lower tail pooled over equiprobable starts."""
    p = u.softmax(x@w)
    n = len(p)
    order = np.argsort(outcome.ravel(),kind='stable')
    cdf = np.cumsum(p.ravel()[order])/n
    threshold = outcome.ravel()[order[np.searchsorted(cdf,u.ALPHA)]]
    shortfall = np.minimum(outcome-threshold,0.)/u.ALPHA
    adjusted = (1.-u.AVERSION)*outcome+u.AVERSION*(threshold+shortfall)
    score = adjusted-KL*np.log(np.maximum(p*p.shape[1],1.e-100))
    mean = (p*score).sum()/n-.5*DECAY*(w@w)
    advantage = score-(p*score).sum(1,keepdims=True)
    grad = (x*(p*advantage)[:,:,None]).sum((0,1))/n-DECAY*w
    return float(mean),grad


def policy(groups,dual):
    train = [r for r in groups if not r['holdout'] and not np.any(r['x'][:,27:29])]
    if len(train)<8:
        raise ValueError('Insufficient fixed-state target interventions')
    x = np.stack([u.fork_features(r['x']) for r in train])
    y = np.stack([r['y'] for r in train])
    values = y[:,:,0]-dual*y[:,:,1]
    # Introduce slot 0, then 1, then the two remaining training slots. Replay all past groups.
    slots = np.array([r['case'] for r in train])
    w = np.zeros(u.N_FORK)
    rounds = []
    seen = 0
    for stop in (1,2,4):
        take = slots<stop
        if not take.any():
            raise ValueError('Empty policy round')
        a,b = x[take],values[take]
        before = objective(w,a,b)[0]
        for _ in range(STEPS):
            _,g = objective(w,a,b)
            w += RATE*g
        after = objective(w,a,b)[0]
        rounds.append(dict(new=len(a)-seen,replayed=seen,before=before,after=after,
                           probabilities=u.softmax(a@w).mean(0).tolist()))
        seen = len(a)
    return w,rounds


def metrics(rows,net):
    x = np.stack([row[0] for row in rows])
    y = np.asarray([row[1:3] for row in rows])
    pred = u.values(net,x)
    dual = float(net['prior']['dual'])
    value = y[:,0]-dual*y[:,1]
    def score(results):
        prob = np.array([q['prob'] for q in results])
        adjusted = np.array([q['gain'] for q in results])-dual*prob
        return dict(mse=float(np.mean((adjusted-value)**2)),
                    brier=float(np.mean((prob-y[:,1])**2)),expected=float(prob.sum()))
    return dict(layouts=len({r[3] for r in rows}),actions=len(rows),breaches=int(y[:,1].sum()),
                v138=score([q['prior'] for q in pred]),v143=score(pred))


def branch_score(groups,net):
    records = []
    for r in groups:
        predictions = u.values(net,r['x'])
        choice = int(np.argmin([u.charge(q) for q in predictions]))
        prior = int(np.argmin([u.charge(q,True) for q in predictions]))
        item = dict(key=r['key'],slot=r['case'],holdout=r['holdout'],selected=choice,prior=prior,
                    pi=u.softmax(u.fork_features(r['x'])@net['policy']).tolist(),predictions=predictions,
                    success=[v['success'] for v in r['outcomes']],labels=r['y'].tolist())
        records.append(item)
    def assess(rows,which):
        picks = [r[which] if which else 0 for r in rows]
        labels = [r['labels'][i] for r,i in zip(rows,picks,strict=True)]
        return dict(count=len(picks),shifts=sum(i!=0 for i in picks),
                    passes=sum(r['success'][i] for r,i in zip(rows,picks,strict=True)),
                    breaches=int(sum(c for _,c in labels)),gain=float(sum(g for g,_ in labels)/max(1,len(picks))))
    def part(holdout):
        group = [r for r in records if r['holdout']==holdout]
        return dict(center=assess(group,None),v138=assess(group,'prior'),v143=assess(group,'selected'))
    return dict(train=part(False),holdout=part(True),records=records)


def retention(dev,holdout):
    a,b = dev['v138'],dev['v143']
    old,new = holdout['center'],holdout['v143']
    return bool(b['mse']<=1.10*a['mse'] and b['brier']<=a['brier']+.01 and
                new['count']==4 and new['passes']>=old['passes'] and new['breaches']<=old['breaches'])


def fit(history,groups):
    if {r['key'] for r in groups}&{r[3] for r in history}:
        raise ValueError('Intervention source in ordinary replay')
    dev = [r for r in history if r[-1]=='development']
    train = [r for r in history if r[-1] in ('legacy','replay')]
    for r in groups:
        if not r['holdout']:
            train.extend((x,g,c,r['key'],'fork') for x,(g,c) in zip(r['x'],r['y'],strict=True))
    if {r[3] for r in dev}&{r[3] for r in train}:
        raise ValueError('Development layout in training')
    net = distribution(np.stack([r[0] for r in train]),np.asarray([r[1:3] for r in train]),safe.load())
    net['policy'],rounds = policy(groups,float(net['prior']['dual']))
    forks = branch_score(groups,net)
    check = metrics(dev,net)
    report = dict(counts=dict(Counter(r[-1] for r in train+dev)),
                  lower_tail=u.ALPHA,aversion=u.AVERSION,mixture=u.MIX,preference=u.PREFERENCE,
                  kl=KL,decay=DECAY,steps=STEPS,rate=RATE,penalty=PENALTY,actions=list(data.ACTIONS),
                  rounds=rounds,training=metrics(train,net),development=check,forks=forks,
                  retained=retention(check,forks['holdout']))
    return {k:v for k,v in net.items() if k!='prior'},report


def run(publish=False):
    if publish and (REPORT.exists() or u.MODEL.exists()):
        raise FileExistsError('Use a fresh V143 policy directory')
    groups = data.forks(read(data.REPORT))
    rows,files = data.historic()
    net,report = fit(rows,groups)
    if publish:
        u.ROOT.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(u.MODEL,**net)
    stored = u.load()
    for k,v in net.items():
        np.testing.assert_allclose(stored[k],v,rtol=1.e-7,atol=1.e-7)
    report.update(inputs=files,prior=digest(safe.MODEL),branches=digest(data.REPORT),weights=digest(u.MODEL))
    if publish:
        save(REPORT,report)
    else:
        compare(report,read(REPORT),'V143 policy')
    print(report['counts'],report['development'],report['forks']['holdout'],report['retained'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
