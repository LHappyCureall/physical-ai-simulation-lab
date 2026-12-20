"""V68 post-hoc audit of fixed-pool choices under three frozen V67 checkpoints."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np

from budget_lab.train import returns
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn,robot
from .score_protocol import verify_schedule

STAGES = ('seed','round1','round2')
PAIRS = (*combinations(STAGES,2),('nolearn','round2'))


def rerank(pool,obs,origin,goal,left,models):
    """Rebuild learned costs independently, keeping feasibility, poses and search terms fixed."""
    active = [j for j,f in enumerate(pool) if f['feasible']]
    fixed = np.array([sum(f[k] for k in ('base_cost_m','onset_cost_m','pose_cost_m',
                                         'underpush_cost_m','fork_cost_m')) for f in pool])
    if not np.isfinite(fixed).all():
        raise ValueError('Invalid fixed cost')
    scores,indices = {},{}
    indices['nolearn'] = min(active,key=fixed.__getitem__,default=None)
    late = left<=2
    move = np.zeros(len(pool))
    if left==2:
        for j,f in enumerate(pool):
            if f['body']:
                miss = np.linalg.norm(np.asarray(f['path'][-1][0][:2])-goal)
                strong = len(f['path'])==2 and f['predicted_hit_mass']>=.50 and miss<=.010
                move[j] = .003 if strong else .015
    features = learn.features(obs,origin,goal,left,pool)
    for stage in STAGES:
        q = scores[stage] = learn.predict(models[stage],features)
        centered = q-(q[active].mean(0) if active else 0.)
        value = .30*(move-(.014 if late else .006)*centered[:,0].clip(-.7,.7))
        policy = -.58*(.00115 if late else .00065)*centered[:,1].clip(-3.,3.)
        reach = -{1:.005,2:.009,3:.002,4:.002}[left]*centered[:,2].clip(-.5,.5)
        cost = fixed+value+policy+reach
        if not np.isfinite(cost).all():
            raise ValueError('Invalid learned cost')
        if stage=='round2' and pool:
            keys = ('value','logit','reach','budget_cost_m','policy_cost_delta_m','reach_cost_m','cost_m')
            actual = [[r[k] for k in keys] for r in pool]
            np.testing.assert_allclose(np.column_stack([q,value,policy,reach,cost]),actual,
                                       rtol=1.e-7,atol=1.e-9)
        indices[stage] = min(active,key=cost.__getitem__,default=None)
    return indices,scores


def decision(plan,action,obs,origin,goal,k,models):
    h = plan.get('horizon')
    if h is None:
        if action is not None or plan['commands']:
            raise ValueError('Missing post-probe search')
        return None
    pool = h['finalists']
    picks,scores = rerank(pool,obs,origin,goal,5-k,models)
    best = picks['round2']
    expected = np.zeros(len(pool))
    if best is not None:
        expected[best] = 1.
    np.testing.assert_array_equal(h['learning']['behavior_p'],expected)
    if h['learning']['mode']!='full' or best!=h['selected']:
        raise ValueError('Deployment disagrees with the full-policy winner')
    if best is None:
        if action is not None or plan['commands']:
            raise ValueError('Executed a rejected queue')
        return None
    if (action is None or pool[best]['commands']!=plan['commands']
            or pool[best]['body']!=h['body']):
        raise ValueError('Executed queue mismatch')
    np.testing.assert_allclose(pool[best]['commands'][0],action,atol=1.e-7,rtol=0.)
    return dict(push=k+1,queue=picks,
                command={s:pool[j]['commands'][0] for s,j in picks.items()},
                body={s:pool[j]['body'] for s,j in picks.items()},
                scores={s:[float(z[best,0]),float(z[best,2])] for s,z in scores.items()})


def trial(stem,split,i,models,layout,*,project=None):
    log = read(stem.with_suffix('.json'))
    if (log['mode'],log['split'],log['case'])!=('full',split,i):
        raise ValueError('Wrong deployment record')
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        obs,actions,goal = z['observed'],z['actions'],z['goal']
        np.testing.assert_allclose(z['initial'],layout[0],rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(goal,layout[1],rtol=0.,atol=1.e-7)
        target,ok,_ = returns(z['state'],z['ticks'],goal)
    plans = log['plans']
    if (len(actions)!=len(target) or len(obs)!=len(target)+1 or len(plans) not in (len(target),len(target)+1)
            or len(plans)>5 or not len(target) or 'horizon' in plans[0]):
        raise ValueError('Incomplete control sequence')
    np.testing.assert_allclose(log['actions'],actions,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(plans[0]['commands'][0],actions[0],rtol=0.,atol=1.e-7)
    rows = []
    for k in range(1,len(plans)):
        action = actions[k] if k<len(actions) else None
        plan = plans[k] if project is None else project(plans[k],goal)
        row = decision(plan,action,obs[k],obs[0],goal,k,models)
        if row is not None:
            row.update(layout=f'{split}-{i:03d}',success=ok,target=float(target[k]))
            rows.append(row)
    return rows


def counts(rows,a,b):
    def diff(field):
        return [r for r in rows if r[field][a]!=r[field][b]]
    changed = diff('command')
    return dict(decisions=len(rows),queue_changes=len(diff('queue')),command_changes=len(changed),
                command_rate=len(changed)/len(rows) if rows else None,body_changes=len(diff('body')),
                layouts=len({r['layout'] for r in rows}),layouts_changed=len({r['layout'] for r in changed}))


def paired_errors(rows,layout_ids,*,seed=68083,draws=5000):
    """Round two minus seed, resampling whole layouts within families on the full-policy actions."""
    if len(layout_ids)!=len(set(layout_ids)):
        raise ValueError('Duplicate input layout')
    target = {key:i for i,key in enumerate(layout_ids)}
    # Counts include scheduled layouts without any post-probe or late action as zero contributions.
    totals = np.zeros((len(layout_ids),8))
    for r in rows:
        a,p = r['scores']['seed']
        b,q = r['scores']['round2']
        value,y = r['target'],float(r['success'])
        late = int(r['push']>=4)
        old,new = (p-y)**2,(q-y)**2
        totals[target[r['layout']]] += [1,late,(a-value)**2,(b-value)**2,old,new,late*old,late*new]
    rng = np.random.default_rng(seed)
    sample = np.zeros((draws+1,8))
    sample[0] = totals.sum(0)
    families = sorted({key.split('-')[0] for key in layout_ids})
    for family in families:
        indices = [j for j,key in enumerate(layout_ids) if key.startswith(family+'-')]
        selected = rng.choice(indices,size=(draws,len(indices)))
        sample[1:] += totals[selected].sum(1)
    n,m,x,z,p,q,late_old,late_new = sample.T
    def interval(delta):
        valid = delta[1:][np.isfinite(delta[1:])]
        return dict(difference=float(delta[0]) if np.isfinite(delta[0]) else None,
                    draws=len(valid),ci95=np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None)
    with np.errstate(invalid='ignore',divide='ignore'):
        return dict(seed=seed,resamples=draws,return_rmse=interval(np.sqrt(z/n)-np.sqrt(x/n)),
                    brier=interval((q-p)/n),late_brier=interval((late_new-late_old)/m))


def summarize(rows,n):
    result = dict(layouts=n,executed_after_probe=len(rows),comparisons={},prediction={})
    for a,b in PAIRS:
        summary = counts(rows,a,b)
        summary['all_layout_rate'] = summary['layouts_changed']/n
        summary['by_push'] = {str(k):counts([r for r in rows if r['push']==k],a,b) for k in range(2,6)}
        summary['changes'] = [{key:r[key] for key in ('layout','push','queue','command','body','success')}
                              for r in rows if r['command'][a]!=r['command'][b]]
        result['comparisons'][a+'_to_'+b] = summary
    for s in STAGES:
        value,p = np.array([r['scores'][s] for r in rows]).T
        target = np.array([r['target'] for r in rows])
        y = np.array([r['success'] for r in rows],float)
        late = np.array([r['push']>=4 for r in rows])
        error = (p-y)**2
        result['prediction'][s] = dict(return_rmse=float(np.sqrt(np.mean((value-target)**2))),
                                       brier=float(error.mean()),late_rows=int(late.sum()),
                                       late_brier=float(error[late].mean()) if late.any() else None)
    return result


def audit(root,publish=False,*,bench=robot,schedule=verify_schedule,project=None,
          bootstrap_seed=68083,label='V68'):
    target = root/'policy.json'
    if publish and target.exists():
        raise FileExistsError(target)
    models,hashes = {},{}
    for stage in STAGES:
        folder = root/'learning'/stage
        hashes[stage] = digest(folder/'weights.npz')
        if read(folder/'training.json')['hashes']['weights']!=hashes[stage]:
            raise ValueError('Checkpoint mismatch')
        models[stage] = learn.load(folder)
    families,modes,generate = schedule(bench,'paired')
    specs = bench.protocol('paired')[1]
    rows,files = [],{}
    for split in families:
        folder = root/'paired'/split
        manifest = read(folder/'manifest.json')
        layouts = generate(split)
        roster = [f'{m}-{i:03d}' for i in range(len(layouts)) for m in modes]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or manifest['seed']!=specs[split][0] or manifest['recordings']!=roster
                or manifest['model_sha256']!=hashes['round2'] or manifest['seed_sha256']!=hashes['seed']
                or (manifest['block'],manifest['split'])!=('paired',split)):
            raise ValueError('Incomplete or inconsistent paired deployment')
        for i,layout in enumerate(layouts):
            stem = folder/f'full-{i:03d}'
            files[f'{split}-{i:03d}'] = [digest(stem.with_suffix(s)) for s in ('.npz','.json')]
            rows.extend(trial(stem,split,i,models,layout,project=project))
    report = dict(weights=hashes,inputs=files,**summarize(rows,len(files)),
                  round2_minus_seed=paired_errors(rows,list(files),seed=bootstrap_seed))
    if publish:
        save(target,report)
    else:
        compare(report,read(target),label+' post-hoc policy audit')
    print('executed',len(rows),'prediction',report['prediction'])
    for k,s in report['comparisons'].items():
        print(k,'commands',s['command_changes'],'bodies',s['body_changes'],'layouts',s['layouts_changed'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
