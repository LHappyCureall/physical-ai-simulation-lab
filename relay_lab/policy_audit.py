"""Measure the isolated effect of the V91–V92 checkpoints on fixed late-action pools."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn,robot,train


NAMES = ('seed','control','weights')
DRAWS = 5000
SEED = 92094


def load():
    info = read(learn.DEST/'training.json')
    models = {}
    for name in NAMES:
        path = learn.DEST/f'{name}.npz'
        if digest(path)!=info['hashes'][name]:
            raise ValueError('Wrong late controller')
        models[name] = learn.load(path)
    return models,info['hashes']


def rehearsal():
    """Look for changes on the 11 V87 training pairs. This is an in-sample diagnostic."""
    models,_ = load()
    _,pairs,files = train.build()
    if files!=read(learn.DEST/'training.json')['inputs']:
        raise ValueError('Training archive changed')
    x,y = train.batch([r for a,b in pairs for r in (a,b)])
    reward = y[:,1].reshape(-1,2)
    cost = np.array([[a.base_cost,b.base_cost] for a,b in pairs])
    panel = []
    for i,(a,b) in enumerate(pairs):
        panel.append(dict(split=a.layout[1],case=a.layout[2],reward=reward[i].tolist(),
                          base_cost_m=cost[i].tolist(),probability={}))
    means = {}
    for name,net in models.items():
        _,p = learn.forward(net,x)
        d = p[::2]-p[1::2]
        delta = (cost[:,1]-cost[:,0]+learn.REACH*d[:,0]+learn.RETURN*d[:,1].clip(-2.,2.))
        prob = 1./(1.+np.exp(-(delta/train.TEMPERATURE).clip(-40.,40.)))
        for record,q in zip(panel,prob,strict=True):
            record['probability'][name] = float(q)
        expected = reward[:,1]+prob*(reward[:,0]-reward[:,1])
        np.testing.assert_allclose(expected.mean(),-train.paired_loss(p,cost,reward)[0])
        means[name] = dict(mean_return=float(expected.mean()),alternatives=int((prob<.5).sum()))
    report = dict(pairs=len(panel),scores=means,cases=panel)
    print(means)
    return report


def rerank(models,plan,state,origin,goal,remaining):
    """Only change the late policy and handoff fees on the recorded V92 candidates."""
    h = plan['horizon']
    pool = h['finalists']
    rows = h['relay']['rows']
    if len(pool)!=len(rows) or h['relay']['mode']!='full':
        raise ValueError('Wrong pool or policy')
    valid = [i for i,r in enumerate(pool) if r['feasible']]
    if h['selected'] not in valid:
        raise ValueError('Invalid action')
    picks = {}
    for name,net in models.items():
        terms = learn.predict(net,pool,state,origin,goal,remaining,
                              plan['estimated_friction'],plan['estimated_mass'])
        total = [f['base_cost_m']+sum((r['risk_m'],r['world_m'],float(u),float(v)))
                 for f,r,(u,v) in zip(pool,rows,terms,strict=True)]
        picks[name] = min(valid,key=total.__getitem__)
        if name=='weights':
            np.testing.assert_allclose(terms,[[r['handoff_m'],r['learn_m']] for r in rows],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(total,[f['cost_m'] for f in pool],atol=1.e-9,rtol=0.)
            if picks[name]!=h['selected']:
                raise ValueError('Failed to reconstruct actual pick')
    picks['off'] = min(valid,key=lambda i: pool[i]['base_cost_m']+sum((rows[i]['risk_m'],rows[i]['world_m'])))
    return {k:dict(index=j,command=pool[j]['commands'][0],body=pool[j]['body']) for k,j in picks.items()}


def changes(rows):
    out = {}
    for name in ('seed','control','off'):
        distinct = []
        queues = bodies = 0
        for r in rows:
            current = r['picks']['weights']
            other = r['picks'][name]
            queues += current['index']!=other['index']
            bodies += current['body']!=other['body']
            if current['command']!=other['command']:
                distinct.append({k:r[k] for k in ('split','case','push','success')})
        out[name] = dict(plans=queues,bodies=bodies,commands=len(distinct),
                         layouts=len({(r['split'],r['case']) for r in distinct}),cases=distinct)
    return out


def measure(rows,keys):
    """Cluster all late strokes from the same start in each bootstrap draw."""
    index = {key:i for i,key in enumerate(keys)}
    if len(index)!=len(keys):
        raise ValueError('Duplicate layout')
    rng = np.random.default_rng(SEED)
    multiplicity = rng.multinomial(len(keys),np.full(len(keys),1./len(keys)),size=DRAWS)
    result = dict(strokes=len(rows),layouts=len({(r['split'],r['case']) for r in rows}))
    for label,col in [('handoff_brier',0),('return_rmse',1)]:
        # There is no handoff target after the last command.
        sample = [r for r in rows if col or r['push']==4]
        sums = np.zeros((len(keys),1+len(NAMES)))
        for r in sample:
            errors = [(r['predictions'][k][col]-r['truth'][col])**2 for k in NAMES]
            sums[index[r['split'],r['case']]] += [1,*errors]
        if not sample:
            raise ValueError('Empty endgame panel')
        values = sums.sum(0)[1:]/len(sample)
        boot = multiplicity@sums
        boot = boot[boot[:,0]>0.]
        draws = boot[:,1:]/boot[:,0:1]
        if col:
            values,draws = np.sqrt(values),np.sqrt(draws)
        stats = dict(n=len(sample),scores=dict(zip(NAMES,values.tolist(),strict=True)),draws=len(draws))
        for j,name in enumerate(NAMES[:-1]):
            stats['weights_minus_'+name] = dict(estimate=float(values[-1]-values[j]),
                ci95=np.percentile(draws[:,-1]-draws[:,j],[2.5,97.5]).tolist())
        result[label] = stats
    return result


def trial(stem,s,i,mode,models):
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = {k:data[k] for k in ('state','ticks','observed','actions','goal')}
    reward,ok,_ = train.returns(z['state'],z['ticks'],z['goal'])
    if ((log['split'],log['case'],log['mode'])!=(s,i,mode) or
            len(reward)!=len(log['actions']) or len(reward)>5):
        raise ValueError('Misidentified rollout')
    for j in range(3,len(reward)):
        x,_ = train.row(log,z,j)
        prediction = {k:learn.forward(net,x[None])[1][0].tolist() for k,net in models.items()}
        record = dict(split=s,case=i,push=j+1,predictions=prediction,success=ok,
                      truth=[train.handoff(z,log['plans'],j) if j==3 else None,float(reward[j])])
        if mode=='full':
            record['picks'] = rerank(models,log['plans'][j],z['observed'][j],z['observed'][0],z['goal'],5-j)
        yield record


def audit(root=robot.ROOT,publish=False):
    target = root/'policy.json'
    if publish and target.exists():
        raise FileExistsError(target)
    models,hashes = load()
    _,splits,_ = robot.protocol('paired')
    records = {m:[] for m in ('v46','full')}
    files,keys = {},[]
    for split in robot.FAMILIES:
        folder = root/'paired'/split
        meta = read(folder/'manifest.json')
        expected = [f'{m}-{i:03d}' for i in range(27) for m in records]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['recordings']!=expected or meta['seed']!=splits[split][0]
                or meta['model_sha256']!=hashes['weights'] or meta['block']!='paired'):
            raise ValueError('Missing paired rollout or changed policy')
        for i in range(27):
            keys.append((split,i))
            for mode in records:
                stem = folder/f'{mode}-{i:03d}'
                for ext in ('.json','.npz'):
                    path = stem.with_suffix(ext)
                    files[path.relative_to(root).as_posix()] = digest(path)
                records[mode].extend(trial(stem,split,i,mode,models))
    report = dict(models=hashes,inputs=files,layouts=len(keys),bootstrap_seed=SEED,
                  scores={m:measure(rows,keys) for m,rows in records.items()},
                  changes=changes(records['full']),trials=records)
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Checkpoint sensitivity')
    print(report['scores'])
    for k,r in report['changes'].items():
        print(k,r['commands'],'changed first commands on',r['layouts'],'layouts')
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=robot.ROOT)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--publish',action='store_true')
    mode.add_argument('--rehearsal',action='store_true')
    args = cli.parse_args()
    if args.rehearsal:
        rehearsal()
    else:
        audit(args.root,args.publish)
