"""Check frozen V96 forecasts against both executions at each post-test intervention."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn,learn_audit,learn_data,robot


PANELS = dict(cases=('factual','alternative'),policy_swaps=('updated','seed'),
              control_swaps=('trained','control'))
# Descriptive ordering checks for measurements separated by a nontrivial gap.
GAPS = dict(lateral_mm=1.,value=.10)


def verified(stem,base,hashes):
    for ext in ('.json','.npz'):
        path = stem.with_suffix(ext)
        if digest(path)!=hashes[path.relative_to(base).as_posix()]:
            raise ValueError('Evidence changed at '+str(stem))
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = {k:data[k] for k in ('state','ticks','goal','actions','observed')}
    return log,z


def forecasts(models,source,z,k):
    """Evaluate every head on the original decision frame before starting either arm."""
    plan = source['plans'][k]
    args = z['observed'][k],z['observed'][0],z['goal'],5-k
    picks = learn_audit.rerank(models,plan,*args)
    h = plan['horizon']
    pool = h['finalists']
    inputs = learn.features(pool,*args,plan['estimated_friction'],plan['estimated_mass'])
    rows = [dict(solver=dict(lateral_mm=float(x[-1]*learn.SCALE_MM))) for x in inputs]
    for name,net in models.items():
        costs,error,value = learn.predict(net,pool,*args,plan['estimated_friction'],
                                          plan['estimated_mass'],diagnostics=True)
        for i,r in enumerate(rows):
            f = pool[i]
            total = f['base_cost_m']+sum((costs[i,0],h['lateral']['rows'][i]['world_m'],costs[i,1]))
            r[name] = dict(lateral_mm=float(error[i]),value=float(value[i]),cost_mm=float(total*1000.))
    return rows,{name:d['index'] for name,d in picks.items()}


def pair(root,kind,item,models,policy,archive):
    s,i,k = item['split'],item['case'],item['push']-1
    if s not in robot.FAMILIES or i not in range(27) or k not in (2,3,4):
        raise ValueError('Bad fork address')
    source,z = verified(root/'paired'/s/f'full-{i:03d}',root,policy['inputs'])
    pred,picks = forecasts(models,source,z,k)
    pool = source['plans'][k]['horizon']['finalists']
    first,other = PANELS[kind]
    if item[first]['index']!=picks['weights'] or (kind!='cases' and item[other]['index']!=picks[other]):
        raise ValueError('Intervention disagrees with the archived checkpoint choices')
    if kind=='cases' and item[first]['side']==item[other]['side']:
        raise ValueError('Require one standard and one directional action')
    arms = []
    for mode in (first,other):
        meta = item[mode]
        j = meta['index']
        if not pool[j]['feasible'] or meta['side']!=pool[j]['side']:
            raise ValueError('Mismatched action')
        log,data = verified(root/'forks'/s/f'{mode}-{i:03d}',root/'forks',archive['files'])
        if (log['split'],log['case'],log['mode'],log['fork_index'])!=(s,i,mode,k):
            raise ValueError('Unexpected replay')
        np.testing.assert_array_equal(data['goal'],z['goal'])
        np.testing.assert_allclose(data['actions'][k],pool[j]['commands'][0],atol=1.e-8,rtol=0.)
        y = learn_data.targets(data)[k]
        _,ok,breach = learn_data.returns(data['state'],data['ticks'],data['goal'])
        lateral = float(learn.SCALE_MM*y[0])
        np.testing.assert_allclose(lateral,meta['after_mm'],atol=1.e-6,rtol=0.)
        if ok!=meta['joint'] or breach!=(meta['peak_mm']>20.):
            raise ValueError('Different task verdict')
        truth = dict(lateral_mm=lateral,value=float(y[1]),pass_joint=ok,breach=breach)
        arms.append(dict(mode=mode,index=j,side=meta['side'],truth=truth,pred=pred[j]))
    a,b = arms
    if pool[a['index']]['commands'][0]==pool[b['index']]['commands'][0]:
        raise ValueError('Same first command')
    return dict(split=s,case=i,push=k+1,picks=picks,arms=arms)


def summary(rows):
    """Compare predictions for executed commands only. Keep the three panels separate."""
    out = dict(pairs=len(rows))
    if not rows:
        return out
    arms = [r['arms'] for r in rows]
    for label,tolerance in GAPS.items():
        real = np.array([[a['truth'][label] for a in ab] for ab in arms])
        delta = real[:,0]-real[:,1]
        separate = np.abs(delta)>tolerance
        out[label] = dict(separated=int(separate.sum()),mean_first_minus_second=float(delta.mean()))
        for key in (('solver',)+learn_audit.NAMES if label=='lateral_mm' else learn_audit.NAMES):
            pred = np.array([[a['pred'][key][label] for a in ab] for ab in arms])
            correct = (pred[:,0]-pred[:,1])*delta>0.
            out[label][key] = dict(mae=float(abs(pred-real).mean()),
                                   rmse=float(np.sqrt(np.mean((pred-real)**2))),
                                   correct=int((correct & separate).sum()))
    return out


def audit(root=robot.ROOT,publish=False):
    target = root/'branch_policy.json'
    if publish and target.exists():
        raise FileExistsError(target)
    inputs = {p:digest(root/p) for p in ('policy.json','forks/results.json')}
    policy,archive = read(root/'policy.json'),read(root/'forks/results.json')
    models,hashes = learn_audit.load()
    if policy['models']!=hashes or policy['layouts']!=108:
        raise ValueError('Require the full frozen policy audit')
    panels = {}
    for kind in PANELS:
        rows = [pair(root,kind,item,models,policy,archive) for item in archive[kind]]
        if len({(r['split'],r['case'],r['push']) for r in rows})!=len(rows):
            raise ValueError('Duplicate restart within panel')
        panels[kind] = dict(summary=summary(rows),cases=rows)
        print(kind,panels[kind]['summary'])
    report = dict(inputs=inputs,models=hashes,gaps=GAPS,panels=panels)
    if publish:
        save(target,report)
    else:
        compare(report,read(target),'Branch forecast checks')
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
