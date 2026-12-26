"""Train V91 terminal feasibility and V92 Monte Carlo control with replay and rollback."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from budget_lab.train import returns
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from recovery_lab import robot as previous

from . import learn


HISTORY = (previous.v60, previous.v64, previous.v68, previous.v72, previous.v76, previous.v80)
ROOT = learn.DEST
TEMPERATURE = .006


@dataclass
class Example:
    group: str
    layout: tuple
    stroke: int
    x: np.ndarray
    y: np.ndarray
    base_cost: float


def partition(i):
    # Both controllers, restarts and continuations belong to the source layout.
    return 'fit' if i<22 else 'retain' if i<24 else 'test'


def handoff(z,plans,j):
    """Did push four finish safely or leave a forecasted fifth-push hit?"""
    if j!=3:
        return 0.
    end = int(z['ticks'][4])
    xy = z['state'][:end+1,:,:2].astype(float)
    if np.linalg.norm(xy[:,1:]-xy[0,1:],axis=2).max()>.020:
        return 0.
    if np.linalg.norm(xy[-1,0]-z['goal'])<=.010:
        return 1.
    candidates = plans[4].get('horizon',{}).get('finalists',[]) if len(plans)>4 else []
    return float(any(f['feasible'] and np.linalg.norm(np.asarray(f['path'][0][0][:2])-z['goal'])<=.010
                     for f in candidates))


def row(log,z,j,*,obs=None):
    plan = log['plans'][j]
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    if not f['feasible']:
        raise ValueError('Logged an infeasible push')
    np.testing.assert_allclose(z['actions'][j],f['commands'][0],rtol=0.,atol=1.e-8)
    x = learn.features([f],z['observed'][j] if obs is None else obs,z['observed'][0],
                       z['goal'],5-j,plan['estimated_friction'],plan['estimated_mass'])[0]
    return x,f.get('base_cost_m',f['cost_m'])


def build():
    examples,twins,sources = [],{},{}
    def trial(stem,layout,group,base,expected,*,resume=False,fork=False):
        key = stem.relative_to(previous.ROOT.parent).as_posix()
        files = [stem.with_suffix(ext) for ext in ('.npz','.json')]
        hashes = [digest(p) for p in files]
        if any(expected[p.relative_to(base).as_posix()]!=sha for p,sha in zip(files,hashes,strict=True)):
            raise ValueError('Archive changed '+key)
        sources[key] = hashes
        log = read(files[1])
        with np.load(files[0],allow_pickle=False) as data:
            z = {k:data[k] for k in ('ticks','goal','state','observed','actions')}
        reward,_,_ = returns(z['state'],z['ticks'],z['goal'])
        if len(reward)!=len(z['actions']) or len(reward)>5:
            raise ValueError('Bad action count')
        start = log['fork_index'] if fork or resume else 0
        for j in range(max(3,start+int(resume)),len(reward)):
            obs = None
            if fork and j==start:
                _,s,i = layout
                with np.load(previous.v84.ROOT/f'paired/{s}/full-{i:03d}.npz',allow_pickle=False) as src:
                    obs = src['observed'][j]
            x,cost = row(log,z,j,obs=obs)
            ex = Example(group,layout,j,x,np.array([handoff(z,log['plans'],j),reward[j]]),cost)
            examples.append(ex)
            if fork and j==start:
                twins.setdefault(layout,{})[log['mode']] = ex

    for cohort in (*HISTORY,previous.v84,previous):
        base = cohort.ROOT
        expected = read(base/'scores/sources.json')
        for split in previous.FAMILIES:
            for i in range(27):
                for mode in ('v46','full'):
                    stem = base/f'paired/{split}/{mode}-{i:03d}'
                    trial(stem,(base.name,split,i),'old' if cohort in HISTORY else
                          'v84' if cohort is previous.v84 else 'v88',base,expected)
    for archive,report,src in [('branches','scores',previous.v84),('resume','results',previous)]:
        base = previous.ROOT/archive
        expected = read(base/(report+'.json'))['sources']
        for name in sorted(expected):
            path = Path(name)
            if path.suffix!='.json' or '-' not in path.stem:
                continue
            i = int(path.stem.split('-')[-1])
            trial(base/path.with_suffix(''),(src.ROOT.name,path.parent.name,i),
                  'fork' if archive=='branches' else 'resume',base,expected,
                  resume=archive=='resume',fork=archive=='branches')
    pairs = [(arms['factual'],arms['alternative']) for arms in twins.values()]
    if not pairs or any(a.layout!=b.layout or a.stroke!=3 or b.stroke!=3 for a,b in pairs):
        raise ValueError('Missing aligned V87 fourth-stroke comparison')
    return examples,pairs,sources


def batch(rows):
    return np.vstack([r.x for r in rows]),np.vstack([r.y for r in rows])


def paired_loss(y,cost,reward):
    """Exact negative expected return for pairs of executed fourth-push options."""
    q = y.reshape(-1,2,2)
    delta = q[:,0]-q[:,1]
    advantage = learn.REACH*delta[:,0]+learn.RETURN*delta[:,1].clip(-2.,2.)
    logits = (cost[:,1]-cost[:,0]+advantage)/TEMPERATURE
    p = 1./(1.+np.exp(-logits.clip(-40.,40.)))
    difference = reward[:,0]-reward[:,1]
    loss = -np.mean(reward[:,1]+p*difference)
    d = -difference*p*(1.-p)/(len(p)*TEMPERATURE)
    g = d[:,None]*np.array([learn.REACH,learn.RETURN])
    g[:,1] *= np.abs(delta[:,1])<2.
    return float(loss),np.stack([g,-g],axis=1).reshape(-1,2)


def gradients(net,x,y,n,cost,reward,direct):
    h,p = learn.forward(net,x)
    d = np.zeros_like(p)
    d[:n,1] = (p[:n,1]-y[:n,1])/n
    mask = x[:n,0]
    d[:n,0] = .40*mask*(p[:n,0]-y[:n,0])/max(mask.sum(),1.)
    d[n:] = direct*paired_loss(p[n:],cost,reward)[1]
    d[n:,0] *= p[n:,0]*(1.-p[n:,0])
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
    steps,lr = (160,.001) if fresh is not None else (360,.006)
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
    use = x[:,0]>0.
    return dict(examples=len(y),fourth=int(use.sum()),reachable=int(y[use,0].sum()),
                brier=float(np.mean((p[use,0]-y[use,0])**2)),
                rmse=float(np.sqrt(np.mean((p[:,1]-y[:,1])**2))))


def keep(base,trial):
    return bool(np.isfinite([trial['rmse'],trial['brier']]).all() and
                trial['rmse']<=base['rmse']+.015 and trial['brier']<=base['brier']+.01)


def optimize(examples,pairs,*,direct=.22):
    fit = [r for r in examples if partition(r.layout[2])=='fit']
    guard = [r for r in examples if partition(r.layout[2])=='retain']
    if {r.layout for r in fit}&{r.layout for r in guard} or any(
            partition(r.layout[2])!='fit' for arms in pairs for r in arms):
        raise ValueError('Validation contamination')
    replay = [r for r in fit if r.group=='old']
    rng = np.random.default_rng(9192)
    net = {k:rng.normal(0.,.14,shape) if len(shape)==2 else np.zeros(shape)
           for k,shape in learn.SHAPES.items()}
    net,warm = update(net,replay,[],pairs,9100,0.)
    seed = net
    rounds = []
    for i,groups in enumerate([('v84','fork'),('v88','resume')]):
        fresh = [r for r in fit if r.group in groups]
        eligible = [r for r in guard if r.group not in ('v88','resume')] if not i else guard
        trial,trace = update(net,replay,fresh,pairs,9200+i,direct)
        before,after = (score(n,eligible) for n in (net,trial))
        rollback = not keep(before,after)
        if not rollback:
            net = trial
        rounds.append(dict(groups=list(groups),replay=len(replay),new=len(fresh),trace=trace,
                           before=before,after=after,rollback=rollback))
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
                             for s in ('fit','retain','test')} for g in ('old','v84','v88','fork','resume')})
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
        report['test'][name] = dict(overall=score(model,test),
                                  recent=score(model,[r for r in test if r.group=='v88']))
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Relay policy')
    print([r['rollback'] for r in summary['rounds']],report['test'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
