"""V103. Paired return gradients for a continuous action proposal policy."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn
from .learn_data import build,partition

ROOT = learn.DEST
TEMPERATURE = 2.
DIRECT = .55
TRUST = .18
ROUNDS = (('v97','v100','forks'),('v101',))
SEED = 101103


def initial():
    rng = np.random.default_rng(SEED)
    net = {k:rng.normal(0.,.08,size=s) if len(s)==2 else np.zeros(s)
           for k,s in learn.SHAPES.items()}
    # Start with broad left/right, direct and short target modes and two nudges.
    net['c'][:] = np.array([[.0,-1., .8,-.6],[.0,1.,-.8,-.6],[.1,0.,0.,0.],
                            [.0,0.,0.,-1.6],[-1.4,-.6,0.,0.],[-1.4,.6,0.,0.]]).ravel()
    return net


def batch(rows):
    return (np.vstack([r.x for r in rows]),np.vstack([r.action for r in rows]),
            np.array([r.reward for r in rows]))


def policy_loss(logp,reward):
    """Exact derivative of negative expected return restricted to two observed actions."""
    logits = (logp[::2]-logp[1::2])/TEMPERATURE
    p = np.exp(-np.logaddexp(0.,-logits))
    gain = reward[::2]-reward[1::2]
    loss = -np.mean(reward[1::2]+p*gain)
    d = -gain*p*(1.-p)/(len(p)*TEMPERATURE)
    return float(loss),np.column_stack((d,-d)).ravel()


def divergence(reference,policy):
    """KL for mode and standardized action. Upper-bounds KL after mixing."""
    log0,m0 = reference
    log1,m1 = policy
    q = np.exp(log0)
    d = (m1-m0)/learn.SD
    kl = q*(log0-log1+.5*(d*d).sum(2))
    grad = np.concatenate(((np.exp(log1)-q)[:,:,None],q[:,:,None]*d/learn.SD),axis=2)
    return float(kl.sum()/len(q)),grad.reshape(len(q),-1)/len(q)


def gradients(net,x,actions,rewards,n,teacher,direct):
    h,w,m = learn.forward(net,x)
    logp,grad = learn.density(w,m,actions)
    weights = np.exp(.55*rewards[:n])
    grad[:n] *= (-weights/weights.sum())[:,None]
    if n<len(x):
        grad[n:] *= direct*policy_loss(logp[n:],rewards[n:])[1][:,None]
    if teacher is not None:
        baseline = learn.forward(teacher,x)[1:]
        grad += TRUST*divergence(baseline,(w,m))[1]
    dh = (grad@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh+.0005*net['w'],b=dh.sum(0),
                v=h.T@grad+.0005*net['v'],c=grad.sum(0))


def metrics(net,rows,teacher=None):
    x,y,_ = batch(rows)
    _,w,m = learn.forward(net,x)
    logp = learn.density(w,m,y)[0]
    p = np.exp(w[:,learn.OTHER]).sum(1)
    result = dict(n=len(y),mean_nll=float(-logp.mean()),neighbors=int(y[:,0].sum()),
                  probability_neighbor=float(p.mean()),body_brier=float(np.mean((p-y[:,0])**2)))
    if teacher is not None:
        result['kl'] = divergence(learn.forward(teacher,x)[1:],(w,m))[0]
    return result


def paired(net,pairs):
    x,y,r = batch([a for ab in pairs for a in ab])
    logp = learn.density(*learn.forward(net,x)[1:],y)[0]
    gain = r[::2]-r[1::2]
    return dict(n=len(pairs),opposite=sum(a.passed!=b.passed for a,b in pairs),
                mean_return=-policy_loss(logp,r)[0],uniform_return=float(r.mean()),
                preferred_better=int(np.sum((logp[::2]-logp[1::2])*gain>0.)),
                ties=int(np.sum(gain==0.)))


def update(start,replay,fresh,pairs,seed,direct):
    net = {k:v.copy() for k,v in start.items()}
    moments,second = [{k:np.zeros_like(v) for k,v in net.items()} for _ in range(2)]
    rng = np.random.default_rng(seed)
    old = batch(replay)
    if fresh:
        new = batch(fresh)
        extra = batch([r for ab in pairs for r in ab])
    steps,lr = (100,.00065) if fresh else (440,.003)
    trace = []
    for i in range(1,steps+1):
        a = rng.integers(len(replay),size=80 if fresh else 96)
        data = [v[a] for v in old]
        if fresh:
            b = rng.integers(len(fresh),size=16)
            data = [np.concatenate([v,s[b],q],axis=0)
                    for v,s,q in zip(data,new,extra,strict=True)]
        g = gradients(net,*data,96,start if fresh else None,direct)
        for k,v in g.items():
            moments[k] = .9*moments[k]+.1*v
            second[k] = .999*second[k]+.001*v*v
            net[k] -= lr*(moments[k]/(1.-.9**i))/(np.sqrt(second[k]/(1.-.999**i))+1.e-8)
        if i==1 or i==steps or i%50==0:
            row = dict(step=i,fit=metrics(net,fresh or replay))
            if fresh:
                row['paired'] = paired(net,pairs)
            trace.append(row)
    return net,trace


def keep(before,after):
    return bool(np.isfinite([after[k] for k in ('mean_nll','body_brier','kl')]).all()
                and after['mean_nll']<=before['mean_nll']+.12
                and after['body_brier']<=before['body_brier']+.015 and after['kl']<=.30)


def optimize(seed,rows,contrasts,*,direct):
    fit = [r for r in rows if partition(r.layout[2])=='fit']
    guard = [r for r in rows if partition(r.layout[2])=='retain']
    replay = [r for r in fit if r.group=='historical']
    if {r.layout for r in fit}&{r.layout for r in guard}:
        raise ValueError('Overlapping train and retention layouts')
    net = seed
    rounds,pairs = [],[]
    for i,groups in enumerate(ROUNDS):
        fresh = [r for r in fit if r.group in groups]
        pairs.extend((a,b) for a,b in contrasts if a.group in groups and partition(a.layout[2])=='fit')
        if len(pairs)!=(42,66)[i] or any(a.layout!=b.layout for a,b in pairs):
            raise ValueError('Missing paired examples')
        trial,trace = update(net,replay,fresh,pairs,SEED+1+i,direct)
        before = metrics(net,guard)
        after = metrics(trial,guard,net)
        rollback = not keep(before,after)
        rounds.append(dict(replay=len(replay),new=len(fresh),groups=list(groups),trace=trace,
                           before=before,after=after,rollback=rollback,
                           pairs_before=paired(net,pairs),pairs_after=paired(trial,pairs)))
        if not rollback:
            net = trial
        replay.extend(fresh)
    return net,dict(direct=direct,rounds=rounds)


def fit(rows,pairs):
    warm = [r for r in rows if r.group=='historical' and partition(r.layout[2])=='fit']
    seed,trace = update(initial(),warm,[],[],SEED,0.)
    weights,training = optimize(seed,rows,pairs,direct=DIRECT)
    control,comparison = optimize(seed,rows,pairs,direct=0.)
    return dict(seed=seed,control=control,weights=weights),dict(pretrain=trace,training=training,
                                                               control=comparison)


def run(publish=False):
    if publish and ROOT.exists():
        raise FileExistsError(ROOT)
    rows,pairs,inputs = build()
    models,report = fit(rows,pairs)
    split = lambda r: partition(r.layout[2])
    test = [r for r in rows if split(r)=='test']
    train_pairs = [(a,b) for a,b in pairs if split(a)=='fit']
    counts = {g:{s:sum(r.group==g and split(r)==s for r in rows) for s in ('fit','retain','test')}
              for g in sorted({r.group for r in rows})}
    report.update(inputs=inputs,counts=counts,pairs=len(train_pairs),hashes={},test={})
    if publish:
        ROOT.mkdir(parents=True)
    for name,net in models.items():
        path = ROOT/(name+'.npz')
        if publish:
            np.savez(path,fields=learn.FIELDS,sd=learn.SD,**net)
        frozen = learn.load(path)
        for k,v in net.items():
            np.testing.assert_allclose(v,frozen[k],rtol=0.,atol=1.e-8)
        report['hashes'][name] = digest(path)
        report['test'][name] = dict(historical=metrics(net,test),
            v100=metrics(net,[r for r in test if r.group=='v100']),
            rehearsal=paired(net,train_pairs),
            newest=paired(net,[(a,b) for a,b in train_pairs if a.group=='v101']))
    path = ROOT/'training.json'
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'Vector policy')
    print('Rollback:',[r['rollback'] for r in report['training']['rounds']],report['test'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
