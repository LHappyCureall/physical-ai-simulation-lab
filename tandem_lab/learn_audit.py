"""Frozen second-push checkpoint swaps and terminal prediction checks on V100 layouts."""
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
SEED = 100094


def load():
    info = read(learn.DEST/'training.json')
    models = {}
    for name in NAMES:
        path = learn.DEST/f'{name}.npz'
        if digest(path)!=info['hashes'][name]:
            raise ValueError('Wrong controllability checkpoint')
        models[name] = learn.load(path)
    return models,info['hashes']


def rehearsal():
    """Check whether the two-option expected return improved on its training pairs."""
    models,_ = load()
    _,pairs,files = train.build()
    if files!=read(learn.DEST/'training.json')['inputs']:
        raise ValueError('Training archive changed')
    rows = {}
    for name,net in models.items():
        recent = [(a,b) for a,b in pairs if a.group=='v97']
        x,y = train.batch([r for ab in recent for r in ab])
        costs = np.array([[a.base_cost,b.base_cost] for a,b in recent])
        reward = y[:,4].reshape(-1,2)
        _,p = learn.forward(net,x)
        deployed = costs+np.array([learn.costs(ab,[True,True]).sum(1) for ab in p.reshape(-1,2,5)])
        first = 1./(1.+np.exp(np.clip((deployed[:,0]-deployed[:,1])/train.TEMPERATURE,-40.,40.)))
        expectation = reward[:,1]+first*(reward[:,0]-reward[:,1])
        np.testing.assert_allclose(expectation.mean(),-train.paired_loss(p,costs,reward)[0])
        decision = deployed.argmin(1)
        rows[name] = dict(mean=float(expectation.mean()),alternatives=int(decision.sum()),
                          greedy_return=float(reward[np.arange(len(recent)),decision].mean()))
    print(rows)
    return rows


def rerank(models,plan,state,origin,goal,remaining):
    """Keep the original angular fees fixed, including any V100 shortcut."""
    h = plan['horizon']
    pool = h['finalists']
    rows = h['tandem']['rows']
    old = h['lateral']['rows']
    if len(pool)!=len(rows) or len(old)!=len(rows) or h['tandem']['mode']!='full' or remaining!=4:
        raise ValueError('Wrong pool, stage or policy')
    valid = [i for i,r in enumerate(pool) if r['feasible']]
    if h['selected'] not in valid:
        raise ValueError('Invalid action')
    picks,gaps = {},{}
    for name,net in models.items():
        terms,out = learn.predict(net,pool,state,origin,goal,remaining,
                                  plan['estimated_friction'],plan['estimated_mass'],diagnostics=True)
        total = [f['total_m']+sum((float(u),float(v),r['geometry_m'],r['spill_m']))
                 for f,r,(u,v) in zip(old,rows,terms,strict=True)]
        picks[name] = min(valid,key=total.__getitem__)
        gaps[name] = (None if len(valid)==1 else
                      float((sorted(total[j] for j in valid)[1]-total[picks[name]])*1000.))
        if name=='weights':
            np.testing.assert_allclose(terms,[[r['joint_m'],r['value_m']] for r in rows],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(total,[f['cost_m'] for f in pool],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(total,[r['total_m'] for r in rows],atol=1.e-9,rtol=0.)
            np.testing.assert_allclose(out,[r['forecast'] for r in rows],atol=1.e-6,rtol=0.)
            if picks[name]!=h['selected']:
                raise ValueError('Failed to reconstruct actual pick')
    off = [f['total_m']+sum((r['geometry_m'],r['spill_m'])) for f,r in zip(old,rows,strict=True)]
    picks['off'] = min(valid,key=off.__getitem__)
    gaps['off'] = (None if len(valid)==1 else
                   float((sorted(off[j] for j in valid)[1]-off[picks['off']])*1000.))
    return {k:dict(index=j,command=pool[j]['commands'][0],body=pool[j]['body'],gap_mm=gaps[k],
                   omitted_angular_sensitive=bool(h['tandem'].get('world_skipped') and
                                                  gaps[k] is not None and gaps[k]<=2.00000001))
            for k,j in picks.items()}


def measure(rows,keys):
    """Compare predictions on the same actions. Preserve the number of layouts per scene."""
    if not rows:
        raise ValueError('No executed second pushes')
    index = {key:i for i,key in enumerate(keys)}
    if len(index)!=len(keys) or len({(r['split'],r['case']) for r in rows})!=len(rows):
        raise ValueError('Duplicate layout')
    rng = np.random.default_rng(SEED)
    multiplicity = np.zeros((DRAWS,len(keys)),dtype=np.int32)
    for family in sorted({s for s,_ in keys}):
        ids = [i for i,k in enumerate(keys) if k[0]==family]
        n = len(ids)
        multiplicity[:,ids] = rng.multinomial(n,np.full(n,1./n),size=DRAWS)
    result = dict(strokes=len(rows),layouts=len(keys),passes=sum(r['success'] for r in rows))
    for col,label in enumerate(['brier','longitudinal_mae_mm','lateral_mae_mm','peak_mae_mm','return_rmse']):
        sums = np.zeros((len(keys),1+len(NAMES)))
        power = 2 if col in (0,4) else 1
        for r in rows:
            errors = [abs(r['predictions'][k][col]-r['truth'][col])**power for k in NAMES]
            sums[index[r['split'],r['case']]] += [1,*errors]
        values = sums.sum(0)[1:]/len(rows)
        boot = multiplicity@sums
        boot = boot[boot[:,0]>0.]
        draws = boot[:,1:]/boot[:,0:1]
        if col==4:
            values,draws = np.sqrt(values),np.sqrt(draws)
        stats = dict(scores=dict(zip(NAMES,values.tolist(),strict=True)),draws=len(draws))
        for j,name in enumerate(NAMES[:-1]):
            stats['weights_minus_'+name] = dict(estimate=float(values[-1]-values[j]),
                ci95=np.percentile(draws[:,-1]-draws[:,j],[2.5,97.5]).tolist())
        result[label] = stats
    return result


def trial(stem,s,i,mode,models):
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = {k:data[k] for k in ('state','ticks','observed','actions','goal')}
    if ((log['split'],log['case'],log['mode'])!=(s,i,mode) or len(z['actions'])!=len(log['actions'])):
        raise ValueError('Misidentified rollout')
    if len(z['actions'])<2:
        return
    item = learn_data.example(log,z,'v100',('tandem',s,i))
    pred = {k:(learn.forward(net,item.x[None])[1][0]*learn.SCALE).tolist() for k,net in models.items()}
    record = dict(split=s,case=i,push=2,predictions=pred,success=bool(item.y[0]),
                  truth=(item.y*learn.SCALE).tolist())
    if mode=='full':
        record['picks'] = rerank(models,log['plans'][1],z['observed'][1],z['observed'][0],z['goal'],4)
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
    possible = {k:sum(r['picks'][k]['omitted_angular_sensitive'] for r in records['full'])
                for k in (*NAMES,'off')}
    report = dict(models=hashes,inputs=files,layouts=len(keys),bootstrap_seed=SEED,
                  fixed_angular_fees=True,possible_shortcut_changes=possible,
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
