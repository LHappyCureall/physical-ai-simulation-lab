"""Audit all V88 physics ticks, V85 hazard predictions and fixed-candidate decisions."""
from argparse import ArgumentParser
from functools import partial as bind
import json
from pathlib import Path

import numpy as np

from bound_lab import backward, score as bound
from passage_lab import score as common
from pose_lab.audit import read
from reach_lab import contact
from stage_lab import score as stage
from . import robot, safety
from .score_protocol import (CONTROLS, COSTS, DESIGN, FAMILIES, GROUPS, INTERVENTIONS,
                             approach, capacity, changes, handoffs, outcomes, second_push,
                             sensitivity, targets, verify_cases, verify_schedule)

FIELDS = (*COSTS, 'hazard')
PHASES = ('approach','descend','push','lift','park','settle')


def validate(h, k, mode):
    keys = {g+'_'+f for g in GROUPS for f in ('rays','proposals')}
    if mode == 'v46':
        if keys & set(h) or any(set(FIELDS)&set(f) for f in h['finalists']):
            raise ValueError('V46 must remain frozen')
        return
    if mode not in CONTROLS or h['learning']['mode']!=mode:
        raise ValueError('Wrong V88 controller')
    enabled = dict(safe=k==1 and mode!='nosafe', recovery=k>1 and mode!='norecover')
    for g in GROUPS:
        n = h[g+'_rays']
        commands = h[g+'_proposals']
        if (type(n) is not int or n<0 or n!=len(commands) or (n and not enabled[g])
                or any(len(q)!=5 or not np.isfinite(q).all() for q in commands)):
            raise ValueError('Malformed or inactive '+g+' proposals')
    if sum(h[g+'_rays'] for g in GROUPS)>h['screened']+h['unsafe_removed']:
        raise ValueError('More proposals than screened inputs')
    for f in h['finalists']:
        a,b,p = (f[key] for key in FIELDS)
        if (not 0.<=p<=1. or not 0.<=a<=.030000001 or not -.020000001<=b<=.020000001
                or (a and not enabled['safe']) or (b and not enabled['recovery'])):
            raise ValueError('Invalid intervention or hazard score')


def project(plans, mode):
    """Remove only the two new fees before applying inherited consistency tests."""
    prior = 'full' if mode in ('nosafe','norecover') else mode
    result = []
    for k,plan in enumerate(plans):
        h = plan.get('horizon')
        if h is not None:
            validate(h,k,mode)
            if mode!='v46':
                pool = [dict(f,cost_m=f['cost_m']-sum(f[key] for key in COSTS)) for f in h['finalists']]
                updated = dict(h, finalists=pool, learning=dict(h['learning'],mode=prior))
                plan = dict(plan,horizon=updated)
        result.append(plan)
    return bound.project(result,prior)


def crossing(z,first):
    """Recompute an independent time of first breach using squared XY displacement."""
    xy = z['state'][:,1:,:2].astype(float)
    squared = np.sum((xy-xy[0])**2,axis=2)
    hit = np.flatnonzero(squared.max(1)>.020**2)
    if (int(hit[0]) if len(hit) else None)!=first:
        raise ValueError('First breach differs from physical scorer')
    if first is None:
        return None
    k = int(z['command_id'][first-1])
    phase = int(z['phase'][first-1])
    if (not 0<=phase<len(PHASES) or not 0<=k<len(z['ticks'])-1
            or not z['ticks'][k]<first<=z['ticks'][k+1]):
        raise ValueError('Inconsistent boundary crossing')
    return dict(tick=first, push=k+1, phase=PHASES[phase], body=int(squared[first].argmax())+1)


def review(s, plan, mode, observed, goal, impulse, inferred, cache):
    """Rescore the same verified candidates. Nothing after the current observation enters."""
    from . import planner
    from .score_rollout import frozen
    h,k = plan['horizon'],s['stroke']
    pool = h['finalists']
    frame = contact.frame(observed[k], inferred)
    bids = []
    for f in pool:
        command = f['commands'][0]
        if not np.isclose(bound.clearance(frame,command),f['clearance_mm'],rtol=0.,atol=1.e-6):
            raise ValueError('Wrong initial hand separation')
        bids.append(dict(body=f['body'],feasible=f['feasible'],first=command,costs={}))
    if pool:
        for variant in INTERVENTIONS:
            data,label = cache,variant
            if variant=='v82':
                data,label = dict(cache,world=frozen(cache['world'])),'full'
            other = planner.counterfactual(pool,data,observed[k],observed[0],goal,robot.BUDGET-k,
                                          label,plan['estimated_friction'],plan['estimated_mass'],
                                          impulse,inferred)
            bound.confirm(pool,other,variant,mode)
            for bid,recorded,test in zip(bids,pool,other,strict=True):
                if variant==mode:
                    np.testing.assert_allclose([recorded[key] for key in FIELDS],
                                               [test[key] for key in FIELDS],rtol=1.e-8,atol=1.e-9)
                if ((variant=='nosafe' and test['safety_cost_m'])
                        or (variant=='norecover' and test['recovery_cost_m'])):
                    raise ValueError('Ablated term survived the fixed-pool replay')
                if variant=='v82' and mode=='full':
                    np.testing.assert_allclose(np.asarray(test['path'])[...,:3],
                                               np.asarray(recorded['path'])[...,:3],rtol=0.,atol=1.e-8)
                bid['costs'][variant] = test['cost_m']
    s.update(review=bids, deployed=mode, selected_index=h['selected'],
             issued=plan['commands'][0] if plan['commands'] else None)
    changes(s)
    if s['queue_length']:
        chosen = pool[h['selected']]
        s['adjustments'].update({key:chosen[key] for key in (*bound.FIELDS,*FIELDS)})


def annotate(row, plans, mode, goal, archive, *, inferred, bank, cache):
    fee = (lambda f,g:0.) if mode=='noworld' else bound.world_fee
    stage.annotate(row,plans,mode,goal,archive,inferred=inferred,bank=bank,projector=project,fee=fee)
    with np.load(archive,allow_pickle=False) as z:
        obs,ticks,paddle = z['observed'],z['ticks'],z['paddle']
        row['crossing'] = crossing(z,row['first_breach_tick'])
    for k,event in enumerate(row['post_probe'],1):
        event['gap_mm'] = bound.clearance(contact.frame(obs[k],inferred),plans[k]['commands'][0])
    row['second_probability'] = None
    if len(row['strokes'])>=2:
        plan = plans[1]
        h = plan['horizon']
        choice = h['finalists'][h['selected']]
        # Same offline classifier for the baseline, which never used the hazard for dispatch.
        estimate = safety.predict(cache['safety'],[choice],obs[1],obs[0],goal,
                                  plan['estimated_friction'],plan['estimated_mass'])
        row['second_probability'] = float(estimate[0])
        if mode not in ('v46','nosafe'):
            np.testing.assert_allclose(estimate[0],choice['hazard'],rtol=0.,atol=1.e-8)
    if mode=='v46':
        return
    from .search import probes
    for s in row['searches']:
        k = s['stroke']
        plan = plans[k]
        h = plan['horizon']
        s.update({key:h[key] for key in bound.COUNTS})
        bound.drive_matches(s,h,obs,goal,inferred,plan,cache)
        # The controller removes duplicates against an earlier GPU shortlist.
        # Recompute the geometric superset before checking the remaining rays.
        if h['safe_rays'] or h['recovery_rays']:
            generated = probes(obs[k],obs[0],goal,contact.frame(obs[k],inferred),
                               plan['estimated_friction'],robot.BUDGET-k)
            candidates = h['safe_proposals']+h['recovery_proposals']
            if len({tuple(u) for u in candidates})!=len(candidates) or any(
                    not np.isclose(generated,u,rtol=0.,atol=1.e-9).all(1).any() for u in candidates):
                raise ValueError('Proposed stroke inconsistent with geometry')
        for g in GROUPS:
            n = h[g+'_rays']
            s[g+'_rays'] = n
            s.update(stage.matches(h,h[g+'_proposals'],[0]*n,g))
        impulse = float(paddle[ticks[k-1]:ticks[k]].sum(dtype=float))
        review(s,plan,mode,obs,goal,impulse,inferred,cache)


def study(cases,modes):
    result = stage.study(cases,modes)
    for mode in modes:
        rows = [r[mode] for r in cases]
        info = result[mode]
        info.update(approach=approach(rows),outcomes=outcomes(rows),second_push=second_push(rows))
        if mode!='v46':
            info.update(capacity=capacity(rows),handoffs=handoffs(rows),
                        rerank=dict(overall=sensitivity(rows),
                                    by_push={str(i):sensitivity(rows,i) for i in range(2,6)}))
    return result


def evaluate(src,block,split,*,partial=False,schedule=verify_schedule):
    from . import learn,world
    cache = dict(world=world.load(robot.WORLD),adapted=learn.load(robot.MODEL),
                 drive=backward.load(robot.DRIVE),safety=safety.load(robot.SAFETY))
    if tuple(read(Path(src)/'manifest.json')['phases'])!=PHASES:
        raise ValueError('Unexpected phase dictionary')
    return stage.evaluate(src,block,split,partial=partial,bench=robot,schedule=schedule,
                          annotator=bind(annotate,cache=cache),aggregate=study,
                          assets=dict(drive=robot.DRIVE,safety=robot.SAFETY))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [row for group in groups.values() for row in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def summarize(studies):
    summary = stage.summarize(studies,bench=robot,design=DESIGN)
    summary['targets'] = targets(summary['full'])
    return summary


def audit(root,*,publish=False):
    return common.audit(root,publish=publish,evaluate_both=evaluate_both,summarize=summarize,
                        independence=robot.independence)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--block',choices=DESIGN)
    cli.add_argument('--split',choices=FAMILIES)
    cli.add_argument('--partial',action='store_true')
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
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','cohorts')},indent=2,allow_nan=False))
