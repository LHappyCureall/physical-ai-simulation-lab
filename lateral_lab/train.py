"""V96 offline Monte Carlo control from historical and forked physical executions."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import learn
from .learn_data import build,partition,batch


ROOT = learn.DEST
TEMPERATURE = .004
GROUPS = (('v88','v87fork','v88resume'),('v92','v92fork'))


def paired_loss(y,cost,reward):
    """Negative expected measured return on pairs. Keep both MPC clips in the derivative."""
    q = y.reshape(-1,2,2).copy()
    active = q[:,:,0]>0.
    q[:,:,0] = np.maximum(q[:,:,0],0.)
    delta = q[:,0]-q[:,1]
    scale = np.array([-learn.LATERAL,learn.RETURN])
    advantage = delta.clip(-2.,2.)@scale
    logits = (cost[:,1]-cost[:,0]+advantage)/TEMPERATURE
    p = 1./(1.+np.exp(-logits.clip(-40.,40.)))
    difference = reward[:,0]-reward[:,1]
    loss = -np.mean(reward[:,1]+p*difference)
    d = -difference*p*(1.-p)/(len(p)*TEMPERATURE)
    g = d[:,None]*scale*(np.abs(delta)<2.)
    both = np.stack([g,-g],axis=1)
    both[:,:,0] *= active
    return float(loss),both.reshape(-1,2)


def gradients(net,x,y,n,cost,reward,direct):
    h,p = learn.forward(net,x)
    d = np.empty_like(p)
    d[:n,1] = (p[:n,1]-y[:n,1])/n
    d[:n,0] = 1.5*(p[:n,0]-y[:n,0]).clip(-.20,.20)/n
    d[n:] = direct*paired_loss(p[n:],cost,reward)[1]
    dh = (d@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh+.0006*net['w'],b=dh.sum(0),v=h.T@d+.0006*net['v'],c=d.sum(0))


def update(start,replay,recent,pairs,seed,direct):
    net = {k:a.copy() for k,a in start.items()}
    rng = np.random.default_rng(seed)
    m,v = [{k:np.zeros_like(a) for k,a in net.items()} for _ in range(2)]
    old = batch(replay)
    fresh = batch(recent) if recent else None
    arms = batch([r for ab in pairs for r in ab])
    cost = np.array([[a.base_cost,b.base_cost] for a,b in pairs])
    reward = arms[1][:,1].reshape(-1,2)
    steps,lr = (160,.0008) if fresh is not None else (420,.005)
    trace = []
    for t in range(1,steps+1):
        i = rng.integers(len(replay),size=80 if fresh is not None else 96)
        j = rng.integers(len(recent),size=16) if fresh is not None else None
        x,y = [np.vstack([a[i],b] if j is None else [a[i],fresh[k][j],b])
               for k,(a,b) in enumerate(zip(old,arms,strict=True))]
        g = gradients(net,x,y,96,cost,reward,direct)
        for key,gradient in g.items():
            m[key] = .9*m[key]+.1*gradient
            v[key] = .999*v[key]+.001*gradient**2
            net[key] -= lr*(m[key]/(1.-.9**t))/(np.sqrt(v[key]/(1.-.999**t))+1.e-8)
        if t in (1,steps) or t%40==0:
            trace.append(dict(step=t,fit=score(net,recent or replay)))
    return net,trace


def score(net,rows):
    x,y = batch(rows)
    p = learn.forward(net,x)[1]
    e = learn.SCALE_MM*abs(np.maximum(p[:,0],0.)-y[:,0])
    prior = learn.SCALE_MM*abs(x[:,-1]-y[:,0])
    return dict(examples=len(rows),lateral_mae_mm=float(e.mean()),
                solver_mae_mm=float(prior.mean()),p95_mm=float(np.percentile(e,95)),
                rmse=float(np.sqrt(np.mean((p[:,1]-y[:,1])**2))))


def keep(base,trial):
    return bool(np.isfinite([trial['rmse'],trial['lateral_mae_mm']]).all() and
                trial['rmse']<=base['rmse']+.015 and
                trial['lateral_mae_mm']<=base['lateral_mae_mm']+.15)


def pair_score(net,pairs):
    x,y = batch([r for ab in pairs for r in ab])
    cost = np.array([[a.base_cost,b.base_cost] for a,b in pairs])
    reward = y[:,1].reshape(-1,2)
    p = learn.forward(net,x)[1]
    loss,_ = paired_loss(p,cost,reward)
    return dict(pairs=len(pairs),mean_return=-loss)


def optimize(examples,pairs,*,direct=.25):
    fit = [r for r in examples if partition(r.layout[2])=='fit']
    guard = [r for r in examples if partition(r.layout[2])=='retain']
    if {r.layout for r in fit}&{r.layout for r in guard} or any(
            partition(r.layout[2])!='fit' for arms in pairs for r in arms):
        raise ValueError('Validation contamination')
    replay = [r for r in fit if r.group=='old']
    rng = np.random.default_rng(9396)
    net = {k:rng.normal(0.,.12,shape) if len(shape)==2 else np.zeros(shape)
           for k,shape in learn.SHAPES.items()}
    first = [ab for ab in pairs if ab[0].group=='v87fork']
    if not first or len(pairs)==len(first):
        raise ValueError('Both waves of physical forks required')
    net,warm = update(net,replay,[],first,9300,0.)
    seed = net
    rounds = []
    for i,groups in enumerate(GROUPS):
        fresh = [r for r in fit if r.group in groups]
        available = first if not i else pairs
        eligible = [r for r in guard if r.group not in GROUPS[1]] if not i else guard
        trial,trace = update(net,replay,fresh,available,9600+i,direct)
        before,after = (score(n,eligible) for n in (net,trial))
        rollback = not keep(before,after)
        if not rollback:
            net = trial
        rounds.append(dict(groups=list(groups),replay=len(replay),new=len(fresh),trace=trace,
                           before=before,after=after,rollback=rollback,pairs=pair_score(net,available)))
        replay += fresh
    return net,seed,dict(pretrain=warm,rounds=rounds)


def run(publish=False):
    target = ROOT/'training.json'
    if publish and ROOT.exists():
        raise FileExistsError(ROOT)
    examples,pairs,sources = build()
    net,seed,summary = optimize(examples,pairs)
    control,_,contrast = optimize(examples,pairs,direct=0.)
    test = [r for r in examples if partition(r.layout[2])=='test']
    report = dict(inputs=sources,pairs=len(pairs),training=summary,control=contrast,hashes={},test={},
                  counts={g:{s:sum(r.group==g and partition(r.layout[2])==s for r in examples)
                             for s in ('fit','retain','test')} for g in ('old',*GROUPS[0],*GROUPS[1])})
    if publish:
        ROOT.mkdir(parents=True)
    for name,model in [('seed',seed),('control',control),('weights',net)]:
        file = ROOT/(name+'.npz')
        if publish:
            np.savez(file,fields=learn.FIELDS,**model)
        loaded = learn.load(file)
        for key,a in model.items():
            np.testing.assert_allclose(a,loaded[key],rtol=0.,atol=1.e-8)
        report['hashes'][name] = digest(file)
        report['test'][name] = dict(overall=score(model,test),training_pairs=pair_score(model,pairs),
                                  recent=score(model,[r for r in test if r.group=='v92']))
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Lateral policy')
    print([r['rollback'] for r in summary['rounds']],report['test'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
