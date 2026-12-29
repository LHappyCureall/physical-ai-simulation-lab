"""Continual early-contact RL with a bounded update over the deployed V124 fee."""
from argparse import ArgumentParser

import numpy as np

from guard_lab import early,early_train as previous
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn
from .learn_data import arrays,history,partition


ROUNDS = 3
STEPS = 96
GAP = .10
TEMPERATURE = 4.


def paired_loss(actor,x,base,old,rewards):
    """Negative expected measured return, differentiated through both cost limits."""
    if (rewards.ndim!=2 or rewards.shape[1]!=2 or not len(rewards)
            or len(x)!=rewards.size or base.shape!=(len(x),) or old.shape!=base.shape):
        raise ValueError('A measured return is required for each of two actions')
    a = np.tanh(x@actor)
    raw = base-6.*a
    delta = raw.clip(-16.,16.)-old
    fee = old+delta.clip(-learn.LIMIT_MM,learn.LIMIT_MM)
    logits = -fee.reshape(-1,2)/TEMPERATURE
    p = np.exp(logits-logits.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    value = (p*rewards).sum(1,keepdims=True)
    d = (p*(value-rewards)/len(rewards)).ravel()
    d *= (6./TEMPERATURE)*(1.-a*a)*(abs(raw)<16.)*(abs(delta)<learn.LIMIT_MM)
    return -float(value.mean()),x.T@d,p


def policy(parent,critic,prior,pairs,guard):
    """Contrast new physical forks with earlier physical forks at matched starts."""
    keys = set()
    for a,b in [*prior,*pairs]:
        if (a.layout!=b.layout or a.push!=b.push or a.push not in (2,3)
                or a.layout in keys or partition(a.layout[2])!='fit'
                or (a.arm,b.arm)!=('stay','swap') or not np.isfinite([a.y,b.y]).all()):
            raise ValueError('Mismatched or ineligible intervention')
        keys.add(a.layout)
    if len(pairs)<ROUNDS or not prior or not len(guard):
        raise ValueError('Missing arrival or retention data')
    x,y,_,_ = arrays([r for pair in [*prior,*pairs] for r in pair])
    old = 1000.*early.cost(early.forward(parent,x))
    ref = 1000.*early.cost(early.forward(parent,guard))
    pred = early.forward(critic,x)
    base = 32.*(pred['breach']-.10)+.5*np.maximum(0.,pred['peak_mm']-14.)-7.*pred['return_value']
    x = x-critic['center']
    rewards = y[:,2].reshape(-1,2)
    gap = abs(rewards[:,1]-rewards[:,0])

    def loss(actor,index):
        slots = (np.asarray(index)[:,None]*2+[0,1]).ravel()
        return paired_loss(actor,x[slots],base[slots],old[slots],rewards[index])

    def summary(actor,index):
        value,_,prob = loss(actor,index)
        selected = prob.argmax(1)
        y = rewards[index]
        clear = gap[index]>GAP
        return dict(pairs=len(index),separated=int(clear.sum()),
                    correct=int((clear&(selected==y.argmax(1))).sum()),swaps=int(selected.sum()),
                    expected=-value,original=float(y[:,0].mean()),oracle=float(y.max(1).mean()),
                    greedy=float(y[np.arange(len(y)),selected].mean()))

    history_ids = np.arange(len(prior))
    new = np.arange(len(prior),len(prior)+len(pairs))
    actor = critic['actor'].copy()
    before = dict(replay=summary(actor,history_ids),new=summary(actor,new))
    previous_value = before['replay']['expected']
    rng = np.random.default_rng(126128)
    seen = history_ids.copy()
    rounds = []
    for batch in np.array_split(rng.permutation(new),ROUNDS):
        previous = -loss(actor,seen)[0]
        ids = np.r_[seen,batch]
        # Revisit earlier controls and weight newly arrived and high-contrast outcomes.
        hard = ids[gap[ids]>GAP]
        replay = np.r_[ids,batch,hard]
        trial = actor.copy()
        for t in range(STEPS):
            _,grad,_ = loss(trial,replay)
            trial -= .065/(1.+.02*t)*(grad+.045*(trial-parent['actor']))
        checks = []
        for alpha in (1.,.5,.25,.125,0.):
            candidate = actor+alpha*(trial-actor)
            old_value = -loss(candidate,seen)[0]
            historical = -loss(candidate,history_ids)[0]
            prediction = early.forward(dict(critic,actor=candidate),guard)
            shift = float(abs(learn.shift_mm(prediction,ref)).mean())
            checks.append(dict(alpha=alpha,seen=old_value,prior=historical,mean_abs_shift_mm=shift))
            if (old_value>=previous-.01 and historical>=previous_value-.01 and shift<=1.75) or alpha==0.:
                actor = candidate
                break
        rounds.append(dict(arrivals=(batch-len(prior)).tolist(),seen=len(ids),hard=len(hard),
                           previous=previous,alpha=alpha,checks=checks,rollback=alpha==0.))
        seen = ids
    after = dict(replay=summary(actor,history_ids),new=summary(actor,new))
    return dict(critic,actor=actor),dict(rounds=rounds,before=before,after=after,steps=STEPS,
                                        temperature_mm=TEMPERATURE,contrast_gap=GAP)


def optimize(parent,rows,prior,pairs):
    if any(partition(r.layout[2])=='test' for r in rows):
        raise ValueError('Withheld examples cannot train or calibrate the model')
    x,y,wave,split = arrays(rows)
    fit,guard = split=='fit',split=='retain'
    older,recent = wave<4,wave==4
    trial,info = previous.fit_critic(parent,x,y,fit&older,fit&recent,3)
    critic,check = previous.retain(parent,trial,x,y,dict(old=guard&older,combined=guard))
    updated,actor = policy(parent,critic,prior,pairs,x[guard])
    return updated,dict(rounds=[dict(wave=4,**info,**check)],policy=actor)


def train(rows,prior,pairs,inputs,branches,publish=False):
    dest = learn.DEST
    if publish and dest.exists():
        raise FileExistsError(dest)
    parent = early.load()['full']
    net,training = optimize(parent,[r for r in rows if partition(r.layout[2])!='test'],prior,pairs)
    x,y,wave,split = arrays(rows)
    push = np.array([r.push for r in rows])
    report = dict(inputs=inputs,branches=branches,training=training,
                  hashes=dict(parent=digest(early.MODEL),history=digest(early.DEST/'training.json')),
                  counts={part:{str(k):int(sum((split==part)&(push==k))) for k in (2,3)}
                          for part in ('fit','retain','test')},test={})
    for key,model in [('parent',parent),('weights',net)]:
        report['test'][key] = {name:previous.evaluate(model,x[q],y[q])
            for name,mask in [('all',push>0),('older',wave<4),('v124',wave==4)]
            if (q:=(split=='test')&mask).any()}
    if publish:
        dest.mkdir(parents=True)
        np.savez(learn.MODEL,fields=early.FIELDS,outputs=early.OUTPUTS,
                 parent=digest(early.MODEL),limit_mm=learn.LIMIT_MM,**net)
    for k,value in learn.load().items():
        np.testing.assert_allclose(value,net[k],atol=1.e-8,rtol=0.)
    report['hashes']['weights'] = digest(learn.MODEL)
    if publish:
        save(dest/'training.json',report)
    else:
        compare(report,read(dest/'training.json'),'V126 continued policy optimization')
    print(report['counts'],report['hashes'])
    print(training['rounds'][0]['alpha'],training['policy'])
    print(report['test'])
    return report


def run(publish=False):
    return train(*history(),publish=publish)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
