"""V121–122. Calibrated contact critic, continual replay and a bounded two-action policy."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import early
from .early_data import arrays,branches,history,partition,COHORTS


SCHEDULE = ((900,.0025),(160,.0008),(160,.0007),(180,.0006))
SCALE = np.array([1.,20.,1.])
STEPS = 80


def fresh():
    rng = np.random.default_rng(121122)
    net = {k:rng.normal(0.,.105,shape) if k in ('w','v') else np.zeros(shape)
           for k,shape in early.SHAPES.items()}
    net['calibration'][:,0] = 1.
    net['c'][0] = -2.
    return net


def metrics(pred,y):
    err = np.column_stack([pred[k] for k in early.OUTPUTS[:3]])-y
    high = y[:,0]==1.
    alarm = (pred['breach']>=.20)|(pred['peak_mm']>=17.)
    return dict(rows=len(y),breaches=int(high.sum()),alarms=int(alarm.sum()),
                detected=int((high&alarm).sum()),predicted_rate=float(pred['breach'].mean()),
                brier=float((err[:,0]**2).mean()),peak_mae_mm=float(abs(err[:,1]).mean()),
                peak_bias_mm=float(err[:,1].mean()),return_mae=float(abs(err[:,2]).mean()),
                return_rmse=float(np.mean(err[:,2]**2)**.5))


def evaluate(net,x,y):
    return metrics(early.forward(net,x),y)


def fit_critic(start,x,y,old,new,wave):
    """Replay older experience, with extra exposure to failures and a sampling correction."""
    rng = np.random.default_rng(1210+wave)
    model = {k:a.copy() for k,a in start.items()}
    keys = ('w','v','b','c')
    m,v = [{k:np.zeros_like(model[k]) for k in keys} for _ in range(2)]
    recent,past = np.flatnonzero(new),np.flatnonzero(old)
    hazard = past[y[past,0]==1.]
    steps,lr = SCHEDULE[wave]
    if not len(recent) or (wave and not len(hazard)):
        raise ValueError('Missing training or breach replay population')
    trace = []
    for t in range(1,steps+1):
        weights = np.ones(96)
        if wave:
            i = np.r_[rng.choice(past,60),rng.choice(hazard,12),rng.choice(recent,24)]
            weights[:72] = 72./(60.+12.*y[i[:72],0]*len(past)/len(hazard))
        else:
            i = rng.choice(recent,96)
        h,p = early.raw_predictions(model,x[i])
        # Cross-entropy on the physical limit and bounded influence for rare large impacts.
        p[:,0] = early.sigmoid(p[:,0])
        d = p-y[i]/SCALE
        d[:,1] = 2.*np.clip(d[:,1],-.6,.6)
        d[:,2] = .5*np.clip(d[:,2],-1.,1.)
        d *= weights[:,None]/len(i)
        dh = (d@model['v'].T)*(1.-h*h)
        gradients = dict(w=x[i].T@dh+.0005*model['w'],b=dh.sum(0),
                         v=h.T@d+.0005*model['v'],c=d.sum(0))
        for k,g in gradients.items():
            m[k] = .9*m[k]+.1*g
            v[k] = .999*v[k]+.001*g*g
            model[k] -= lr*(m[k]/(1.-.9**t))/(np.sqrt(v[k]/(1.-.999**t))+1.e-8)
        if t in (1,steps) or t%80==0:
            trace.append(dict(step=t,fit=evaluate(model,x[new],y[new])))
    return model,dict(rows=len(recent),history=len(past),historical_breaches=len(hazard),
                      replayed_breaches=12*steps if wave else 0,trace=trace)


def keep(before,after):
    return all(np.isfinite(after[k]) and after[k]<=before[k]+tol for k,tol in
               [('brier',.004),('peak_mae_mm',.20),('return_rmse',.020)])


def retain(base,trial,x,y,masks):
    before = {k:evaluate(base,x[q],y[q]) for k,q in masks.items()}
    checks = []
    for alpha in (1.,.5,.25,.125):
        candidate = {k:base[k]+alpha*(trial[k]-base[k]) for k in trial}
        after = {k:evaluate(candidate,x[q],y[q]) for k,q in masks.items()}
        ok = all(keep(before[k],after[k]) for k in before)
        checks.append(dict(alpha=alpha,after=after,accepted=ok))
        if ok:
            return candidate,dict(before=before,checks=checks,alpha=alpha,rollback=False)
    return base,dict(before=before,checks=checks,alpha=0.,rollback=True)


def calibrate(start,x,y):
    """Fit three monotone affine maps on retention data. The breach map works in log odds."""
    model = {k:a.copy() for k,a in start.items()}
    p = early.raw_predictions(model,x)[1]
    for j in range(3):
        z = np.column_stack((p[:,j],np.ones(len(p))))
        target = y[:,j]/SCALE[j]
        coef = np.array([1.,0.])
        for _ in range(10 if j==0 else 1):
            u = z@coef
            if j==0:
                u = early.sigmoid(u)
                weight = u*(1.-u)
            else:
                weight = np.ones(len(u))
            # Modest shrinkage to the identity on small retention cohorts.
            reg = np.diag([5.,1.])
            gradient = z.T@(u-target)+reg@(coef-[1.,0.])
            coef -= np.linalg.solve(z.T@(weight[:,None]*z)+reg,gradient)
            coef[0] = np.clip(coef[0],.4,1.8)
        model['calibration'][j] = coef
    return model


def paired_loss(actor,x,base_mm,rewards):
    """Negative exact two-action expected return, with derivative through bounded fees."""
    if x.shape[0]!=2*len(rewards) or rewards.shape!=(len(rewards),2):
        raise ValueError('Expected exactly two measured actions per layout')
    a = np.tanh(x@actor)
    fee = base_mm-6.*a
    logits = -fee.clip(-16.,16.).reshape(-1,2)/4.
    prob = np.exp(logits-logits.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    expectation = (prob*rewards).sum(1,keepdims=True)
    d = prob*(expectation-rewards)/len(rewards)
    da = d.ravel()*1.5*(abs(fee)<16.)
    return -float(expectation.mean()),x.T@((1.-a*a)*da)


def pair_metrics(net,x,rewards,base_mm):
    a = np.tanh(x@net['actor'])
    scores = -(base_mm-6.*a).clip(-16.,16.).reshape(-1,2)
    chosen = scores.argmax(1)
    clear = np.abs(np.diff(rewards,axis=1)[:,0])>.10
    return dict(rows=len(rewards),swaps=int(chosen.sum()),separated=int(clear.sum()),
                correct=int(((chosen==rewards.argmax(1))&clear).sum()),
                greedy=float(rewards[np.arange(len(rewards)),chosen].mean()),
                expected=-paired_loss(net['actor'],x,base_mm,rewards)[0],
                original=float(rewards[:,0].mean()),oracle=float(rewards.max(1).mean()))


def policy(start,pairs,retention):
    """Three cumulative updates on disjoint arrivals, revisiting high-contrast outcomes."""
    if len(pairs)<3:
        raise ValueError('Require at least three measured pairs')
    x,y,_,_ = arrays([r for ab in pairs for r in ab])
    net = {k:a.copy() for k,a in start.items()}
    p = early.forward(net,x)
    x = x-net['center']
    retention = retention-net['center']
    base = 32.*(p['breach']-.1)+.5*np.maximum(0.,p['peak_mm']-14.)-7.*p['return_value']
    rewards = y[:,2].reshape(-1,2)
    gap = np.abs(np.diff(rewards,axis=1)[:,0])
    before = pair_metrics(net,x,rewards,base)
    rng = np.random.default_rng(122)
    past,rounds = [],[]
    for batch in np.array_split(rng.permutation(len(pairs)),3):
        previous = np.asarray(past,dtype=int)
        prev_slots = (2*previous[:,None]+[0,1]).ravel()
        past.extend(batch.tolist())
        ids = np.asarray(past)
        hard = ids[gap[ids]>.10]
        replay = np.r_[ids,hard]
        slots = (2*replay[:,None]+[0,1]).ravel()
        old = net['actor'].copy()
        trial = old.copy()
        for t in range(STEPS):
            _,grad = paired_loss(trial,x[slots],base[slots],rewards[replay])
            trial -= (.055/(1.+.02*t))*(grad+.12*trial)
        prior = (-paired_loss(old,x[prev_slots],base[prev_slots],rewards[previous])[0]
                 if len(previous) else None)
        checks = []
        for alpha in (1.,.5,.25,.125,0.):
            actor = old+alpha*(trial-old)
            # There is no measured counterfactual for the historical holdout.
            # Bound shifts there instead of imputing returns for unexecuted actions.
            shift = float(np.mean(6.*abs(np.tanh(retention@actor))))
            retained = (-paired_loss(actor,x[prev_slots],base[prev_slots],rewards[previous])[0]
                        if len(previous) else None)
            checks.append(dict(alpha=alpha,mean_abs_shift_mm=shift,old_return=retained))
            if (shift<=2.5 and (prior is None or retained>=prior-.01)) or not alpha:
                net['actor'] = actor
                break
        rounds.append(dict(arrivals=batch.tolist(),seen=len(ids),contrast_replay=len(hard),
                           previous_return=prior,checks=checks,rollback=not bool(alpha)))
    return net,dict(rounds=rounds,before=before,after=pair_metrics(net,x,rewards,base),
                    steps=STEPS,replay_gap=.10)


def optimize(rows,pairs):
    if any(partition(r.layout[2])=='test' for r in rows):
        raise ValueError('Withheld examples cannot train or calibrate the model')
    for a,b in pairs:
        if (a.layout!=b.layout or a.push!=b.push or a.push not in (2,3)
                or partition(a.layout[2])!='fit' or (a.arm,b.arm)!=('stay','swap')):
            raise ValueError('Mismatched physical pair')
    x,y,wave,split = arrays(rows)
    fit,guard = split=='fit',split=='retain'
    seed,init = fit_critic(fresh(),x,y,fit&(wave<0),fit&(wave==0),0)
    net,rounds = seed,[]
    for i in (1,2,3):
        trial,info = fit_critic(net,x,y,fit&(wave<i),fit&(wave==i),i)
        net,tests = retain(net,trial,x,y,dict(old=guard&(wave<i),combined=guard&(wave<=i)))
        rounds.append(dict(wave=i,**info,**tests))
    calibration = calibrate(net,x[guard],y[guard])
    control,info = retain(net,calibration,x,y,dict(old=guard&(wave<3),combined=guard))
    # Remove the common feature offset before a tanh policy update. Otherwise
    # even an action-independent offset can saturate both arms of a pair.
    control['center'] = x[fit].mean(0)
    full,actor = policy(control,pairs,x[guard]) if pairs else (control,None)
    return dict(weights=full,control=control,seed=seed),dict(
        pretrain=init,rounds=rounds,calibration=info,policy=actor)


def train(rows,inputs,publish=False):
    dest = early.DEST
    if publish and dest.exists():
        raise FileExistsError(dest)
    rows,pairs,forks = branches(rows,inputs)
    train = [r for r in rows if partition(r.layout[2])!='test']
    nets,training = optimize(train,pairs)
    x,y,_,split = arrays(rows)
    push = np.array([r.push for r in rows])
    report = dict(cohorts=[[m.ROOT.name for m in group] for group in COHORTS],
                  inputs=inputs,branches=forks,training=training,hashes={},test={},
                  counts={label:{str(j):int(sum((push==j)&(split==label))) for j in (2,3)}
                          for label in ('fit','retain','test')})
    if publish:
        dest.mkdir(parents=True)
    for name,net in nets.items():
        path = dest/(name+'.npz')
        if publish:
            np.savez(path,fields=early.FIELDS,outputs=early.OUTPUTS,**net)
        for k,a in early._load(path).items():
            np.testing.assert_allclose(a,net[k],atol=1.e-8,rtol=0.)
        report['hashes'][name] = digest(path)
        report['test'][name] = {label:evaluate(net,x[q],y[q]) for label,mask in
            [('all',push>0),('second',push==2),('third',push==3)] if (q:=(split=='test')&mask).any()}
    if publish:
        save(dest/'training.json',report)
    else:
        compare(report,read(dest/'training.json'),'Guard early contact training')
    print(report['counts'],[r['alpha'] for r in training['rounds']],report['hashes'])
    print(training['policy'],report['test']['weights'])
    return report


def run(publish=False):
    return train(*history(),publish=publish)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
