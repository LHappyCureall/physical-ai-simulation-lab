"""Offline branch policy optimization with historical replay and two retention checks."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import learn
from .learn_data import build,partition,batch


ROOT = learn.DEST
TEMPERATURE = .005
GROUPS = (('recent','v92fork'),('v96','v97'))
DIRECT = .18


def paired_loss(y,cost,reward):
    """Expected negative measured return of a two-command soft policy."""
    terms = learn.cost_inputs(y)
    delta = terms[1::2]-terms[::2]
    scale = np.array([learn.JOINT,learn.VALUE])
    logits = (cost[:,1]-cost[:,0]+delta.clip(-2.,2.)@scale)/TEMPERATURE
    p = 1./(1.+np.exp(-logits.clip(-40.,40.)))
    gap = reward[:,0]-reward[:,1]
    loss = -np.mean(reward[:,1]+p*gap)
    d = -gap*p*(1.-p)/(len(p)*TEMPERATURE)
    d *= np.abs(logits)<40.
    g = d[:,None]*scale*(np.abs(delta)<2.)
    arm = np.column_stack((g[:,0,None]*learn.JOINT_WEIGHTS,-g[:,1]))
    return float(loss),np.stack([-arm,arm],axis=1).reshape(-1,5)


def gradients(net,x,y,n,cost,reward,direct):
    h,p = learn.forward(net,x)
    d = np.empty_like(p)
    d[:n,0] = .45*(p[:n,0]-y[:n,0])/n
    d[:n,1:4] = .60*(p[:n,1:4]-y[:n,1:4]).clip(-.50,.50)/n
    d[:n,4] = (p[:n,4]-y[:n,4])/n
    d[n:] = direct*paired_loss(p[n:],cost,reward)[1]
    d[n:,0] *= p[n:,0]*(1.-p[n:,0])
    d[:,1:4] *= -np.expm1(-p[:,1:4])
    dh = (d@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh+.0008*net['w'],b=dh.sum(0),v=h.T@d+.0008*net['v'],c=d.sum(0))


def update(start,replay,recent,pairs,seed,direct):
    net = {k:a.copy() for k,a in start.items()}
    rng = np.random.default_rng(seed)
    m,v = [{k:np.zeros_like(a) for k,a in net.items()} for _ in range(2)]
    old = batch(replay)
    fresh = batch(recent) if recent else None
    arms = batch([r for ab in pairs for r in ab])
    cost = np.array([[a.base_cost,b.base_cost] for a,b in pairs])
    reward = arms[1][:,4].reshape(-1,2)
    steps,lr = (120,.0006) if fresh is not None else (340,.004)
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
    mae = abs(p[:,1:4]-y[:,1:4]).mean(axis=0)*20.
    return dict(examples=len(rows),passes=int(y[:,0].sum()),
                brier=float(np.mean((p[:,0]-y[:,0])**2)),geometry_mae_mm=mae.tolist(),
                rmse=float(np.sqrt(np.mean((p[:,4]-y[:,4])**2))))


def keep(base,trial):
    geom = np.asarray(trial['geometry_mae_mm'])
    return bool(np.isfinite([trial['rmse'],trial['brier'],*geom]).all() and
                trial['rmse']<=base['rmse']+.015 and trial['brier']<=base['brier']+.01 and
                np.all(geom<=np.asarray(base['geometry_mae_mm'])+.40))


def pair_score(net,pairs):
    x,y = batch([r for ab in pairs for r in ab])
    cost = np.array([[a.base_cost,b.base_cost] for a,b in pairs])
    reward = y[:,4].reshape(-1,2)
    p = learn.forward(net,x)[1]
    loss,_ = paired_loss(p,cost,reward)
    return dict(pairs=len(pairs),mean_return=-loss,
                separated=int((abs(reward[:,0]-reward[:,1])>.1).sum()),
                opposite_outcomes=int((y[::2,0]!=y[1::2,0]).sum()))


def optimize(examples,pairs,*,direct=DIRECT):
    fit = [r for r in examples if partition(r.layout[2])=='fit']
    guard = [r for r in examples if partition(r.layout[2])=='retain']
    if {r.layout for r in fit}&{r.layout for r in guard} or any(
            partition(r.layout[2])!='fit' for arms in pairs for r in arms):
        raise ValueError('Validation contamination')
    replay = [r for r in fit if r.group=='old']
    rng = np.random.default_rng(97100)
    net = {k:rng.normal(0.,.11,shape) if len(shape)==2 else np.zeros(shape)
           for k,shape in learn.SHAPES.items()}
    first = [ab for ab in pairs if ab[0].group=='v92fork']
    if len(first)!=3 or len(pairs)!=35:
        raise ValueError('Require three historical and 32 new training forks')
    net,warm = update(net,replay,[],first,9700,0.)
    seed = net
    rounds = []
    for i,groups in enumerate(GROUPS):
        fresh = [r for r in fit if r.group in groups]
        available = first if not i else pairs
        eligible = [r for r in guard if r.group not in GROUPS[1]] if not i else guard
        trial,trace = update(net,replay,fresh,available,10000+i,direct)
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
            np.savez(file,fields=learn.FIELDS,outputs=learn.OUTPUTS,**model)
        loaded = learn.load(file)
        for key,a in model.items():
            np.testing.assert_allclose(a,loaded[key],rtol=0.,atol=1.e-8)
        report['hashes'][name] = digest(file)
        report['test'][name] = dict(overall=score(model,test),training_pairs=pair_score(model,pairs),
                                  recent=score(model,[r for r in test if r.group=='v96']))
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Tandem policy')
    print([r['rollback'] for r in summary['rounds']],report['test'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
