"""Checkpoint ablations on V96. Forecast errors and changes in the first issued command."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from relay_lab.policy_audit import changes
from . import learn,learn_data,robot,train


NAMES = ('seed','control','weights')
DRAWS = 5000
SEED = 96094


def load():
    info = read(learn.DEST/'training.json')
    models = {}
    for name in NAMES:
        path = learn.DEST/f'{name}.npz'
        if digest(path)!=info['hashes'][name]:
            raise ValueError('Wrong lateral checkpoint')
        models[name] = learn.load(path)
    return models,info['hashes']


def rehearsal():
    """Replay the training objective only. Its examples are explicitly in-sample."""
    models,_ = load()
    _,pairs,files = train.build()
    if files!=read(learn.DEST/'training.json')['inputs']:
        raise ValueError('Training archive changed')
    x,y = train.batch([r for ab in pairs for r in ab])
    reward = y[:,1].reshape(-1,2)
    cost = np.array([[a.base_cost,b.base_cost] for a,b in pairs])
    outcomes = []
    for i,(a,b) in enumerate(pairs):
        outcomes.append(dict(source=a.group,split=a.layout[1],case=a.layout[2],push=a.stroke+1,
                             return_pair=reward[i].tolist(),probability={}))
    for name,net in models.items():
        _,p = learn.forward(net,x)
        for i,arms in enumerate(p.reshape(-1,2,2)):
            total = cost[i]+learn.costs(arms,[True,True]).sum(axis=1)
            first = 1./(1.+np.exp(np.clip((total[0]-total[1])/train.TEMPERATURE,-40.,40.)))
            outcomes[i]['probability'][name] = float(first)
        prob = np.array([p['probability'][name] for p in outcomes])
        value = reward[:,1]+prob*(reward[:,0]-reward[:,1])
        np.testing.assert_allclose(value.mean(),-train.paired_loss(p,cost,reward)[0])
    for group in ('v87fork','v92fork'):
        rows = [r for r in outcomes if r['source']==group]
        def mean_return(name):
            return float(np.mean([b+r['probability'][name]*(a-b) for r in rows
                                  for a,b in [r['return_pair']]]))
        delta = [abs(a-b) for r in rows for a,b in [r['return_pair']]]
        print(group,len(rows),'|gap| > 0.1',sum(d>.1 for d in delta),
              'mean return',{k:mean_return(k) for k in NAMES})
    return outcomes


def rerank(models,plan,state,origin,goal,remaining):
    """Keep feasible proposals, world score and observed pose fixed."""
    h = plan['horizon']
    pool = h['finalists']
    rows = h['lateral']['rows']
    if len(pool)!=len(rows) or h['lateral']['mode']!='full' or remaining not in (1,2,3):
        raise ValueError('Wrong pool, stage or policy')
    valid = [i for i,r in enumerate(pool) if r['feasible']]
    if h['selected'] not in valid:
        raise ValueError('Invalid action')
    picks = {}
    for name,net in models.items():
        terms,mm,value = learn.predict(net,pool,state,origin,goal,remaining,
                                       plan['estimated_friction'],plan['estimated_mass'],diagnostics=True)
        total = [f['base_cost_m']+sum((float(u),r['world_m'],float(v)))
                 for f,r,(u,v) in zip(pool,rows,terms,strict=True)]
        picks[name] = min(valid,key=total.__getitem__)
        if name=='weights':
            np.testing.assert_allclose(terms,[[r['lateral_m'],r['learn_m']] for r in rows],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(total,[f['cost_m'] for f in pool],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(mm,[r['lateral_mm'] for r in rows],atol=1.e-6,rtol=0.)
            np.testing.assert_allclose(value,[r['return_value'] for r in rows],atol=1.e-8,rtol=0.)
            if picks[name]!=h['selected']:
                raise ValueError('Failed to reconstruct actual pick')
    picks['off'] = min(valid,key=lambda i: pool[i]['base_cost_m']+rows[i]['world_m'])
    return {k:dict(index=j,command=pool[j]['commands'][0],body=pool[j]['body']) for k,j in picks.items()}


def measure(rows,keys):
    """Resample the same layouts for every checkpoint, preserving all pushes in each."""
    if not rows:
        raise ValueError('No executed late pushes')
    index = {key:i for i,key in enumerate(keys)}
    if len(index)!=len(keys):
        raise ValueError('Duplicate layout')
    rng = np.random.default_rng(SEED)
    multiplicity = np.zeros((DRAWS,len(keys)),dtype=np.int32)
    for family in sorted({s for s,_ in keys}):
        ids = [i for i,k in enumerate(keys) if k[0]==family]
        n = len(ids)
        multiplicity[:,ids] = rng.multinomial(n,np.full(n,1./n),size=DRAWS)
    result = dict(strokes=len(rows),layouts=len({(r['split'],r['case']) for r in rows}))
    for col,label in enumerate(['lateral_mae_mm','return_rmse']):
        names = NAMES if col else ('solver',*NAMES)
        sums = np.zeros((len(keys),1+len(names)))
        for r in rows:
            errors = [abs(r['predictions'][k][col]-r['truth'][col])**(col+1) for k in names]
            sums[index[r['split'],r['case']]] += [1,*errors]
        values = sums.sum(0)[1:]/len(rows)
        boot = multiplicity@sums
        boot = boot[boot[:,0]>0.]
        draws = boot[:,1:]/boot[:,0:1]
        if col:
            values,draws = np.sqrt(values),np.sqrt(draws)
        stats = dict(scores=dict(zip(names,values.tolist(),strict=True)),draws=len(draws))
        for j,name in enumerate(names[:-1]):
            stats['weights_minus_'+name] = dict(estimate=float(values[-1]-values[j]),
                ci95=np.percentile(draws[:,-1]-draws[:,j],[2.5,97.5]).tolist())
        result[label] = stats
    return result


def trial(stem,s,i,mode,models):
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = {k:data[k] for k in ('state','ticks','observed','actions','goal')}
    y = learn_data.targets(z)
    _,ok,_ = learn_data.returns(z['state'],z['ticks'],z['goal'])
    if ((log['split'],log['case'],log['mode'])!=(s,i,mode) or len(y)!=len(log['actions'])):
        raise ValueError('Misidentified rollout')
    for j in range(2,len(y)):
        x,_ = learn_data.row(log,z,j)
        pred = dict(solver=[float(x[-1]*learn.SCALE_MM),None])
        for k,net in models.items():
            lateral,value = learn.forward(net,x[None])[1][0]
            pred[k] = [float(max(0.,lateral)*learn.SCALE_MM),float(value)]
        record = dict(split=s,case=i,push=j+1,predictions=pred,success=ok,
                      truth=[float(y[j,0]*learn.SCALE_MM),float(y[j,1])])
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
