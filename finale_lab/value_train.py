"""Train V117–118 with physical Monte Carlo returns and two-arm policy gradients."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import value
from .value_data import arrays,history,branches,COHORTS,partition


DIRECT = .15
SCHEDULE = ((560,.003),(160,.0009),(160,.0007),(180,.00065))


def paired_loss(p,rewards):
    """Exact negative policy return and its derivative over two measured actions per prefix."""
    logits = (p@value.UTILITY).reshape(-1,2)/value.TEMPERATURE
    prob = np.exp(logits-logits.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    expectation = (rewards*prob).sum(1,keepdims=True)
    grad = prob*(expectation-rewards)/(value.TEMPERATURE*len(rewards))
    return -float(expectation.mean()),grad.reshape(-1,1)*value.UTILITY


def gradients(net,x,y,weights,rewards,direct):
    h,p = value.forward(net,x)
    n = len(y)
    d = np.empty_like(p)
    d[:n] = (p[:n]-y)*weights[:,None]*np.array([.6,1.,.6])/n
    if len(rewards):
        d[n:] = direct*paired_loss(p[n:],rewards)[1]
        d[n:,0] *= p[n:,0]*(1.-p[n:,0])
    d[:,2] *= -np.expm1(-p[:,2])
    dh = (d@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh+.0006*net['w'],b=dh.sum(0),v=h.T@d+.0006*net['v'],c=d.sum(0))


def metrics(pred,truth):
    diff = pred-truth
    return dict(n=len(pred),joint=float(truth[:,0].mean()),predicted=float(pred[:,0].mean()),
                brier=float(np.mean(diff[:,0]**2)),return_rmse=float(np.mean(diff[:,1]**2)**.5),
                return_mae=float(abs(diff[:,1]).mean()),miss_mae_mm=float(abs(diff[:,2]).mean()))


def evaluate(net,x,y,mask):
    p = value.forward(net,x[mask])[1]
    return metrics(p*value.SCALE,y[mask]*value.SCALE)


def preference(net,pairs):
    if not pairs:
        return None
    x,y,_,_ = arrays([r for ab in pairs for r in ab])
    p = value.forward(net,x)[1]
    r = y[:,1].reshape(-1,2)
    chosen = (p@value.UTILITY).reshape(-1,2).argmax(1)
    gap = abs(r[:,0]-r[:,1])
    return dict(pairs=len(r),swap=int(chosen.sum()),opposite=int((y[::2,0]!=y[1::2,0]).sum()),
                separated=int(sum(gap>.1)),correct=int(sum((gap>.1)&(chosen==r.argmax(1)))),
                fixed_stay=float(r[:,0].mean()),oracle=float(r.max(1).mean()),
                greedy=float(r[np.arange(len(r)),chosen].mean()),expected=-paired_loss(p,r)[0])


def update(start,x,y,old,new,wave,pairs,direct):
    net = {k:a.copy() for k,a in start.items()}
    rng = np.random.default_rng(11810+wave)
    m,v = [{k:np.zeros_like(a) for k,a in net.items()} for _ in range(2)]
    recent,replay = np.flatnonzero(new),np.flatnonzero(old)
    failures = replay[y[replay,0]==0]
    steps,lr = SCHEDULE[wave]
    rewards,px = np.empty((0,2)),np.empty((0,x.shape[1]))
    if pairs:
        px,py,_,_ = arrays([r for ab in pairs for r in ab])
        rewards = py[:,1].reshape(-1,2)
    trace = []
    for t in range(1,steps+1):
        weights = np.ones(96)
        if wave:
            # Failure replay is stratified. Correct its sampling bias in regression.
            i = np.r_[rng.choice(replay,60),rng.choice(failures,12),rng.choice(recent,24)]
            weights[:72] = 72./(60.+12.*(y[i[:72],0]==0)*len(replay)/len(failures))
        else:
            i = rng.choice(recent,96)
        g = gradients(net,np.vstack((x[i],px)),y[i],weights,rewards,direct)
        for key,grad in g.items():
            m[key] = .9*m[key]+.1*grad
            v[key] = .999*v[key]+.001*grad**2
            net[key] -= lr*(m[key]/(1.-.9**t))/(np.sqrt(v[key]/(1.-.999**t))+1.e-8)
        if t in (1,steps) or t%80==0:
            trace.append(dict(step=t,fit=evaluate(net,x,y,new)))
    return net,dict(rows=len(recent),history=len(replay),failed_history=len(failures),
                    explicit_failure_draws=12*steps if wave else 0,trace=trace)


def keep(a,b):
    return all(np.isfinite(b[k]) and b[k]<=a[k]+tolerance for k,tolerance in
               [('brier',.010),('return_rmse',.020),('miss_mae_mm',.40)])


def retain(base,trial,x,y,masks):
    """Backtrack on retention layouts only. Restore the prior net if every step fails."""
    checks = []
    before = {key:evaluate(base,x,y,m) for key,m in masks.items()}
    for alpha in (1.,.5,.25,.125):
        candidate = {k:base[k]+alpha*(trial[k]-base[k]) for k in trial}
        after = {key:evaluate(candidate,x,y,m) for key,m in masks.items()}
        ok = all(keep(before[k],after[k]) for k in before)
        checks.append(dict(alpha=alpha,after=after,accepted=ok))
        if ok:
            return candidate,dict(before=before,checks=checks,alpha=alpha,rollback=False)
    return base,dict(before=before,checks=checks,alpha=0.,rollback=True)


def optimize(rows,pairs,direct=DIRECT):
    if (any(partition(r.layout[2])=='test' for r in rows) or
            any(partition(r.layout[2])!='fit' or r.push!=4 for ab in pairs for r in ab)):
        raise ValueError('Withheld or invalid training input')
    x,y,wave,split = arrays(rows)
    # Limit the influence of a small matched sample without relaxing the pose gate.
    direct *= min(1.,len(pairs)/12.)
    fit,guard = split=='fit',split=='retain'
    rng = np.random.default_rng(117118)
    start = {k:rng.normal(0.,.12,shape) if len(shape)==2 else np.zeros(shape)
             for k,shape in value.SHAPES.items()}
    seed,warm = update(start,x,y,fit&(wave<0),fit&(wave==0),0,[],0.)
    net,rounds = seed,[]
    for i in (1,2,3):
        available = pairs if i==3 else []
        trial,info = update(net,x,y,fit&(wave<i),fit&(wave==i),i,available,direct)
        masks = dict(previous=guard&(wave<i),combined=guard&(wave<=i))
        net,checks = retain(net,trial,x,y,masks)
        rounds.append(dict(wave=i,**info,**checks,train_pairs=preference(net,available)))
    return net,seed,dict(pretrain=warm,rounds=rounds,direct=direct)


def run(publish=False,historical=False):
    root = value.DEST
    if publish and (historical or root.exists()):
        raise FileExistsError('Publication requires the full paired data and an unused destination')
    rows,inputs = history()
    if historical:
        model,_,report = optimize([r for r in rows if partition(r.layout[2])!='test'],[])
        path = root.parents[2]/'runs/finale-history.npz'
        path.parent.mkdir(exist_ok=True)
        np.savez(path,fields=value.FIELDS,outputs=value.OUTPUTS,**model)
        print(path,len(rows),[r['alpha'] for r in report['rounds']])
        return
    rows,pairs,audit = branches(rows,inputs)
    train = [r for r in rows if partition(r.layout[2])!='test']
    final,seed,training = optimize(train,pairs)
    control,_,contrast = optimize(train,pairs,direct=0.)
    report = dict(inputs=inputs,cohorts=[[mod.ROOT.name for mod in group] for group in COHORTS],
                  branches=audit,training=training,control=contrast,hashes={},test={},counts={})
    x,y,wave,split = arrays(rows)
    fourth = np.array([r.push==4 for r in rows])
    for label in ('fit','retain','test'):
        mask = split==label
        report['counts'][label] = dict(fourth=int(sum(mask&fourth)),fifth=int(sum(mask&~fourth)))
    if publish:
        root.mkdir(parents=True)
    for name,model in [('seed',seed),('control',control),('weights',final)]:
        path = root/(name+'.npz')
        if publish:
            np.savez(path,fields=value.FIELDS,outputs=value.OUTPUTS,**model)
        loaded = value.load(path)
        for k,a in model.items():
            np.testing.assert_allclose(a,loaded[k],rtol=0.,atol=1.e-8)
        report['hashes'][name] = digest(path)
        report['test'][name] = {k:evaluate(model,x,y,(split=='test')&m) for k,m in
                                [('all',wave>=0),('fourth',fourth),('fifth',~fourth),('v116',wave==3)]}
    target = root/'training.json'
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Finale value learning')
    print(report['counts'],[r['alpha'] for r in training['rounds']],report['hashes'])
    print(training['rounds'][-1]['train_pairs'],report['test']['weights'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--historical',action='store_true')
    run(**vars(cli.parse_args()))
