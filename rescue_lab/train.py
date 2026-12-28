"""V110: two continual updates with measured rewards and counterfactual feasibility."""
from argparse import ArgumentParser

import numpy as np

from anchor_lab import learn_critic,train as previous
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from vector_lab import train as replay
from . import learn,learn_data,learn_support

ROOT = learn.DEST
SEED = 110112
GROUPS = (('v108','ablate108','fork108'),('v109',))


def fit(rows,contrasts):
    fit = [r for r in rows if learn_data.partition(r.layout)=='fit']
    guard = [r for r in rows if learn_data.partition(r.layout)=='retain']
    if {r.layout for r in fit}&{r.layout for r in guard}:
        raise ValueError('Contaminated replay')
    prior = learn.previous.load()
    seed = {k:prior[k] for k in learn.SHAPES}
    pool = [r for r in fit if not any(r.group in g for g in GROUPS)]
    available = {r.group for r in pool}
    # Control deploys the previous actor and the unexpanded shortlist. Clone is
    # an extra, offline-only diagnostic with the two new paired losses disabled.
    models = dict(seed=seed,control=seed,clone=seed,weights=seed)
    report = dict(training=dict(rounds=[]),clone=dict(rounds=[]),critics=[])
    for i,groups in enumerate(GROUPS):
        fresh = [r for r in fit if r.group in groups]
        available.update(groups)
        pairs = [(a,b) for a,b in contrasts if a.group in available and learn_data.partition(a.layout)=='fit']
        if len(pairs)!=(114,138)[i]:
            raise ValueError('Wrong number of physical branch pairs')
        teacher,detail = learn_critic.targets(pool+fresh,pairs)
        report['critics'].append(detail)
        for model,tag,direct in [('weights','training',True),('clone','clone',False)]:
            base = models[model]
            trial,trace = previous.update(base,pool,fresh,pairs,teacher,SEED+i,direct)
            before,after = replay.metrics(base,guard),replay.metrics(trial,guard,base)
            rollback = not replay.keep(before,after)
            if not rollback:
                models[model] = trial
            report[tag]['rounds'].append(dict(replay=len(pool),new=len(fresh),groups=list(groups),
                direct=direct,trace=trace,before=before,after=after,rollback=rollback,
                pairs_before=replay.paired(base,pairs),pairs_after=replay.paired(trial,pairs)))
        pool.extend(fresh)
    return models,learn_critic.fit(pool),report


def run(publish=False):
    if publish and ROOT.exists():
        raise FileExistsError(ROOT)
    rows,pairs,examples,inputs = learn_data.build()
    shared,support = learn_support.train(examples)
    models,critic,report = fit(rows,pairs)
    test = [r for r in rows if learn_data.partition(r.layout)=='test']
    contrasts = [(a,b) for a,b in pairs if learn_data.partition(a.layout)=='fit']
    counts = {g:{s:sum(r.group==g and learn_data.partition(r.layout)==s for r in rows)
                 for s in ('fit','retain','test')} for g in sorted({r.group for r in rows})}
    x,y,r = replay.batch(test)
    q,_,_ = learn.value(critic,x,y)
    report.update(inputs=inputs,counts=counts,pairs=len(contrasts),hashes={},test={},
                  support=support,v108=digest(learn.previous.MODEL),
                  critic_rmse=float(np.mean((q-r)**2)**.5))
    if report['v108']!=read(learn.previous.DEST/'training.json')['hashes']['weights']:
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
        report['test'][name] = dict(historical=replay.metrics(net,test),
            rehearsal=replay.paired(net,contrasts),
            newest=replay.paired(net,[ab for ab in contrasts if ab[0].group=='v109']))
    path = ROOT/'training.json'
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'V110 policy')
    print('Rollback:',[r['rollback'] for r in report['training']['rounds']],
          'Cutoff:',support['cutoff'],'Return:',report['test']['weights']['rehearsal'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
