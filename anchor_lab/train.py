"""V105 and V107. Calibrated support, conservative paired learning and distillation."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from vector_lab import learn as sampler,train as previous
from . import learn,learn_critic,learn_data,learn_support

ROOT = learn.DEST
PG = .45
DISTILL = .35
TRUST = .25
SEED = 105107
ROUNDS = (('v104','check104'),('v105',))


def preference(logp,teacher):
    """Binary cross entropy of distilled choice between the two logged contacts."""
    margin = (logp[1::2]-logp[::2])/previous.TEMPERATURE
    p = np.exp(-np.logaddexp(0.,-margin))
    loss = np.mean(np.logaddexp(0.,margin)-teacher*margin)
    d = (p-teacher)/(len(p)*previous.TEMPERATURE)
    return float(loss),np.column_stack((-d,d)).ravel()


def gradients(net,x,y,r,n,initial,teacher,direct):
    h,w,m = learn.forward(net,x)
    ll,grad = learn.density(w,m,y)
    a = np.exp(.55*r[:n])
    grad[:n] *= (-a/a.sum())[:,None]
    _,pg = previous.policy_loss(ll[n:],r[n:])
    _,distill = preference(ll[n:],teacher)
    grad[n:] *= (direct*(PG*pg+DISTILL*distill))[:,None]
    baseline = learn.forward(initial,x)[1:]
    grad += TRUST*previous.divergence(baseline,(w,m))[1]
    dh = (grad@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh+.0005*net['w'],b=dh.sum(0),
                v=h.T@grad+.0005*net['v'],c=grad.sum(0))


def update(start,replay,fresh,pairs,teacher,seed,direct):
    old,new,arms = (previous.batch(q) for q in (replay,fresh,[t for ab in pairs for t in ab]))
    net = {k:v.copy() for k,v in start.items()}
    moments,second = [{k:np.zeros_like(v) for k,v in net.items()} for _ in range(2)]
    rng = np.random.default_rng(seed)
    trace = []
    for i in range(1,121):
        a,b = rng.integers(len(replay),size=80),rng.integers(len(fresh),size=16)
        data = [np.concatenate([v[a],s[b],q],axis=0) for v,s,q in zip(old,new,arms,strict=True)]
        g = gradients(net,*data,96,start,teacher,direct)
        for k,v in g.items():
            moments[k] = .9*moments[k]+.1*v
            second[k] = .999*second[k]+.001*v*v
            net[k] -= .0007*(moments[k]/(1.-.9**i))/(np.sqrt(second[k]/(1.-.999**i))+1.e-8)
        if i==1 or i%40==0:
            ll = learn.density(*learn.forward(net,arms[0])[1:],arms[1])[0]
            trace.append(dict(step=i,fit=previous.metrics(net,fresh),paired=previous.paired(net,pairs),
                              distillation_ce=preference(ll,teacher)[0]))
    return net,trace


def fit(rows,contrasts):
    fit = [r for r in rows if learn_data.partition(r.layout[2])=='fit']
    guard = [r for r in rows if learn_data.partition(r.layout[2])=='retain']
    if {r.layout for r in guard}&{r.layout for r in fit}:
        raise ValueError('Contaminated retention split')
    seed = sampler.load()
    replay = [r for r in fit if not any(r.group in g for g in ROUNDS)]
    available = set(r.group for r in replay)
    models = dict(seed=seed,control=seed,weights=seed)
    report = dict(training=dict(rounds=[]),control=dict(rounds=[]),critics=[])
    for i,groups in enumerate(ROUNDS):
        fresh = [r for r in fit if r.group in groups]
        available.update(groups)
        pairs = [(a,b) for a,b in contrasts if a.group in available and learn_data.partition(a.layout[2])=='fit']
        if len(pairs)!=(78,102)[i]:
            raise ValueError('Missing old or new branch rewards')
        teacher,detail = learn_critic.targets(replay+fresh,pairs)
        report['critics'].append(detail)
        for name,kind,direct in [('weights','training',True),('control','control',False)]:
            base = models[name]
            trial,trace = update(base,replay,fresh,pairs,teacher,SEED+i,direct)
            before = previous.metrics(base,guard)
            after = previous.metrics(trial,guard,base)
            rollback = not previous.keep(before,after)
            if not rollback:
                models[name] = trial
            report[kind]['rounds'].append(dict(replay=len(replay),new=len(fresh),groups=list(groups),
                direct=direct,trace=trace,before=before,after=after,rollback=rollback,
                pairs_before=previous.paired(base,pairs),pairs_after=previous.paired(trial,pairs)))
        replay.extend(fresh)
    return models,learn_critic.fit(replay),report


def run(publish=False):
    if publish and ROOT.exists():
        raise FileExistsError(ROOT)
    rows,pairs,examples,inputs = learn_data.build()
    shared,support = learn_support.train(examples)
    models,critic,report = fit(rows,pairs)
    split = lambda r: learn_data.partition(r.layout[2])
    test = [r for r in rows if split(r)=='test']
    train_pairs = [(a,b) for a,b in pairs if split(a)=='fit']
    counts = {g:{s:sum(r.group==g and split(r)==s for r in rows) for s in ('fit','retain','test')}
              for g in sorted({r.group for r in rows})}
    x,y,r = previous.batch(test)
    q,_,_ = learn.value(critic,x,y)
    report.update(inputs=inputs,counts=counts,pairs=len(train_pairs),hashes={},test={},
                  support=support,v103=digest(sampler.MODEL),critic_rmse=float(np.mean((q-r)**2)**.5))
    if report['v103']!=read(sampler.DEST/'training.json')['hashes']['weights']:
        raise ValueError('Changed prior checkpoint')
    if publish:
        ROOT.mkdir(parents=True)
    for name,net in models.items():
        path = ROOT/(name+'.npz')
        if publish:
            np.savez(path,fields=learn.FIELDS,sd=learn.SD,support=learn.SUPPORT,**net,**shared,**critic)
        frozen = learn.load(path)
        for k,v in {**net,**shared,**critic}.items():
            np.testing.assert_allclose(v,frozen[k],rtol=0.,atol=1.e-8)
        report['hashes'][name] = digest(path)
        report['test'][name] = dict(historical=previous.metrics(net,test),
            v104=previous.metrics(net,[r for r in test if r.group=='v104']),
            rehearsal=previous.paired(net,train_pairs),
            newest=previous.paired(net,[(a,b) for a,b in train_pairs if a.group=='v105']))
    path = ROOT/'training.json'
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'Anchor policy')
    print('Rollback:',[r['rollback'] for r in report['training']['rounds']],report['support'],report['test'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
