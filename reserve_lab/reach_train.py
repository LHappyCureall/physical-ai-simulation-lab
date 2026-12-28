"""Train or reproduce remaining-budget forecasts from locked V60–112 recordings."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import reach
from .reach_data import COHORTS,arrays,build


def gradients(net,x,y,weights):
    h,p = reach.forward(net,x)
    # BCE for joint success and urgency, squared error for conditional means.
    d = p-y
    d[:,1] *= -np.expm1(-p[:,1])
    d *= weights[:,None]*np.array([1.,.7,1.,.6])/len(x)
    dh = (d@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh+.0004*net['w'],b=dh.sum(0),
                v=h.T@d+.0004*net['v'],c=d.sum(0))


def measures(predicted,actual):
    if len(predicted)!=len(actual) or not len(actual):
        raise ValueError('Empty or mismatched decision set')
    diff = predicted-actual
    return dict(n=len(actual),joint=float(actual[:,0].mean()),predicted=float(predicted[:,0].mean()),
                brier=float(np.mean(diff[:,0]**2)),shortfall_mae_mm=float(abs(diff[:,1]).mean()),
                progress_mae_mm=float(abs(diff[:,2]).mean()),urgency=float(actual[:,3].mean()),
                predicted_urgency=float(predicted[:,3].mean()),urgency_brier=float(np.mean(diff[:,3]**2)))


def evaluate(net,x,y,mask):
    p = reach.forward(net,x[mask])[1]
    return measures(p*reach.SCALE,y[mask]*reach.SCALE)


def keep(before,after):
    return all(np.isfinite(after[k]) and after[k]<=before[k]+tol for k,tol in
               [('brier',.010),('urgency_brier',.010),('shortfall_mae_mm',.40),('progress_mae_mm',.50)])


def update(start,x,y,old,new,wave):
    net = {k:a.copy() for k,a in start.items()}
    rng = np.random.default_rng(11310+wave)
    m,v = [{k:np.zeros_like(a) for k,a in net.items()} for _ in range(2)]
    fresh,replay = np.flatnonzero(new),np.flatnonzero(old)
    failures = replay[y[replay,0]==0]
    steps,lr = (180,.00085) if wave else (540,.004)
    trace = []
    for t in range(1,steps+1):
        if wave:
            # 64 historical draws plus 16 explicit failure replays.
            # Importance-correct that mixture to preserve the historical base rate.
            i = np.r_[rng.choice(replay,64),rng.choice(failures,16),rng.choice(fresh,48)]
            weight = np.ones(len(i))
            weight[:80] = 1./(.8+.2*(y[i[:80],0]==0)*len(replay)/len(failures))
        else:
            i = rng.choice(fresh,128)
            weight = np.ones(len(i))
        g = gradients(net,x[i],y[i],weight)
        for key,grad in g.items():
            m[key] = .9*m[key]+.1*grad
            v[key] = .999*v[key]+.001*grad**2
            net[key] -= lr*(m[key]/(1.-.9**t))/(np.sqrt(v[key]/(1.-.999**t))+1.e-8)
        if t==1 or t%90==0:
            trace.append(dict(step=t,fit=evaluate(net,x,y,new)))
    return net,dict(rows=len(fresh),history=len(replay),failed_history=len(failures),
                    explicit_failure_draws=16*steps if wave else 0,trace=trace)


def optimize(x,y,wave,split):
    if not np.isin(split,['fit','retain']).all():
        raise ValueError('Test rows cannot enter learning')
    train,guard = split=='fit',split=='retain'
    rng = np.random.default_rng(113116)
    start = {k:rng.normal(0.,.14,shape) if len(shape)==2 else np.zeros(shape)
             for k,shape in reach.SHAPES.items()}
    seed,warm = update(start,x,y,train&(wave<0),train&(wave==0),0)
    net = seed
    rounds = []
    for i in (1,2):
        trial,info = update(net,x,y,train&(wave<i),train&(wave==i),i)
        checks = {}
        for label,mask in [('previous',guard&(wave<i)),('combined',guard&(wave<=i))]:
            before,after = (evaluate(model,x,y,mask) for model in (net,trial))
            checks[label] = dict(before=before,after=after,accepted=keep(before,after))
        rollback = not all(c['accepted'] for c in checks.values())
        if not rollback:
            net = trial
        rounds.append(dict(wave=i,checks=checks,rollback=rollback,**info))
    return seed,net,dict(pretrain=warm,rounds=rounds)


def run(publish=False):
    root = reach.DEST
    if publish and root.exists():
        raise FileExistsError(root)
    rows,inputs = build()
    x,y,wave,split = arrays(rows)
    eligible = split!='test'
    seed,net,training = optimize(x[eligible],y[eligible],wave[eligible],split[eligible])
    report = dict(inputs=inputs,cohorts=[[mod.ROOT.name for mod in group] for group in COHORTS],
                  training=training,hashes={},test={},counts={})
    if publish:
        root.mkdir(parents=True)
    conditional = np.array([r.conditional for r in rows])
    issued = np.array([r.issued for r in rows])
    push = np.array([r.push for r in rows])
    for label in ('fit','retain','test'):
        mask = split==label
        report['counts'][label] = dict(searches=int(sum(mask&~conditional)),stops=int(sum(mask&~issued)),
                                       issued=int(sum(mask&conditional)))
    for name,model in [('seed',seed),('weights',net)]:
        path = root/(name+'.npz')
        if publish:
            np.savez(path,fields=reach.FIELDS,outputs=reach.OUTPUTS,**model)
        loaded = reach.load(path)
        for key,a in model.items():
            np.testing.assert_allclose(a,loaded[key],rtol=0.,atol=1.e-8)
        report['hashes'][name] = digest(path)
        report['test'][name] = {
            label:{key:evaluate(model,x,y,(split=='test')&mask&subset) for key,subset in
                   [('all',wave>=0),('recent',wave==2),('third',push==3),('fourth',push==4)]}
            for label,mask in [('search',~conditional),('command',conditional)]}
    target = root/'training.json'
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Remaining budget training')
    print(report['counts'],[r['rollback'] for r in training['rounds']],report['hashes'])
    print(report['test']['weights'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
