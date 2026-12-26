"""V100. Audit all physical ticks, both cost layers, and the executed second command."""
from argparse import ArgumentParser
from functools import partial as bind
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from lateral_lab import learn as late, score as lateral
from passage_lab import score as common
from . import learn, robot
from .score_protocol import (DESIGN,FAMILIES,changes,inference,interventions,joint,prices,sensitivity,
                             tradeoffs,verify_cases,verify_schedule,world_active)


def review(s,p,mode,obs,goal,*,net):
    from .planner import exposure
    h,k = p['horizon'],s['stroke']
    pool,choice,layer = h['finalists'],h['selected'],h.get('tandem')
    if (layer is not None)!=(mode!='v46' and choice is not None):
        raise ValueError('Missing or unexpected V100 adjustment')
    if layer is None:
        lateral.review(s,p,mode)
        if mode!='v46':
            s['tandem_index'] = None
            for f in s['review']:
                f['costs'] = dict.fromkeys(('base','prior',*DESIGN['ablate'][2]),f['costs']['full'])
            changes(s)
        return

    # Reconstruct the ranking immediately before the new layer. The prior
    # includes the late V96 costs and the V98 confidence-weighted spin cost.
    disabled = mode=='nosecond' and k==1
    before = h['lateral']['rows']
    j = layer['prior']
    if (layer['mode']!=mode or not 0<=j<len(pool) or len(before)!=len(pool)):
        raise ValueError('Wrong policy or prior')
    skipped = layer['world_skipped']
    expected_skip = False
    if world_active(mode,k,s['allowed']):
        from .planner import separated
        base = [r['total_m']-r['world_m'] for r in before]
        expected_skip = bool(separated(pool,layer['rows'],base))
    if skipped is not expected_skip:
        raise ValueError('Incorrect V98 cost-gap shortcut')
    prior_mode = 'noworld' if mode=='noworld' or disabled or skipped else 'full'
    ranked = [dict(f,cost_m=r['total_m']) for f,r in zip(pool,before)]
    previous = dict(h,finalists=ranked,selected=j)
    lateral.review(dict(s,body=pool[j]['body']),dict(horizon=previous,commands=pool[j]['commands']),
                   prior_mode,world_from=2)
    estimates,y = learn.predict(net,pool,obs[k],obs[0],goal,5-k,p['estimated_friction'],
                                p['estimated_mass'],diagnostics=True)
    geometry = exposure(pool,obs[0],goal)
    entries = []
    for i,(f,first,r) in enumerate(zip(pool,before,layer['rows'],strict=True)):
        fees = dict(first,prior_m=first['total_m'])
        fees.update(r)
        add = sum(r[key] for key in ('joint_m','geometry_m','spill_m','value_m'))
        if (not isfinite(add) or not isclose(first['total_m']+add,r['total_m'],abs_tol=1.e-12)
                or r['total_m']!=f['cost_m'] or
                (y is None)!=(r['forecast'] is None) or
                ((mode=='nojoint' or disabled) and (r['geometry_m'] or r['spill_m']))):
            raise ValueError('Incorrect V100 cost or control intervention')
        a,b = estimates[i]
        expected = [a, *geometry[i]] if not disabled and mode!='nojoint' else [0.,0.,0.]
        expected.append(0. if mode=='nolearn' or disabled else b)
        np.testing.assert_allclose([r['joint_m'],r['geometry_m'],r['spill_m'],r['value_m']],
                                   expected,atol=1.e-9,rtol=0.)
        if y is not None:
            if np.shape(r['forecast'])!=(5,):
                raise ValueError('Require all five V100 forecast outputs')
            np.testing.assert_allclose(r['forecast'],y[i],atol=1.e-7,rtol=0.)
        entries.append(dict(first=f['commands'][0],body=f['body'],feasible=f['feasible'],
                            side=first['side'],costs=prices(f['base_cost_m'],fees,k)))
        if i==choice:
            s['fees'] = dict(fees,world_skipped=skipped)
    s.update(proposed=sum(q['proposed'] for q in h['levels']),side_proposed=h.get('side_proposed',0),
             review=entries,selected_index=choice,prior_index=h['lateral']['prior'],tandem_index=j,
             deployed=mode,issued=p['commands'][0])
    changes(s)


def study(cases,modes):
    out = lateral.study(cases,modes,sensitivity=sensitivity,interventions=interventions)
    for m in modes:
        out[m]['joint'] = joint([r[m] for r in cases])
        out[m]['inference'] = inference([r[m] for r in cases])
    for a,b in combinations(modes,2):
        out['paired'][a+'_vs_'+b]['tradeoffs'] = tradeoffs(cases,a,b)
    return out


def evaluate(src,block,split,*,partial=False,schedule=verify_schedule):
    inspect = bind(lateral.annotate,net=late.load(robot.SEED),inspect=bind(review,net=learn.load(robot.MODEL)))
    return lateral.evaluate(src,block,split,partial=partial,schedule=schedule,bench=robot,measure=study,
                            inspect=inspect,extra=dict(seed=robot.SEED))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def independent():
    counts = robot.independence()
    if counts['v100']!=120 or counts['v100_gate']!=12:
        raise ValueError('Incorrect independent counts')
    return counts


def summarize(studies):
    return lateral.summarize(studies,bench=robot,design=DESIGN,counts=independent)


def audit(root,*,publish=False):
    return common.audit(root,publish=publish,evaluate_both=evaluate_both,summarize=summarize,
                        independence=independent)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--block',choices=DESIGN)
    cli.add_argument('--split',choices=FAMILIES)
    cli.add_argument('--partial',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Choose --block [--split NAME [--partial]] for inspection or --publish for a full run')
    if args.split:
        src = args.root if (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src,args.block,args.split,partial=args.partial)
    elif args.block:
        result = evaluate_both(args.root,args.block)
    else:
        result = audit(args.root,publish=args.publish)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','cohorts')},allow_nan=False))
