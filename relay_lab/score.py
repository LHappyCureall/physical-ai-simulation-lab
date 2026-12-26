"""Audit V92 all-tick outcomes, second-push consequences and closed-loop actions."""
from argparse import ArgumentParser
from functools import partial as bind
from itertools import combinations
import json
from math import isclose
from pathlib import Path

import numpy as np

from budget_lab import score_metrics as metrics
from clearance_lab.score import opening
from cycle_lab import score as cycle
from cycle_lab.score_protocol import impulse_review
from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from recovery_lab import impact, safety
from recovery_lab.score import crossing, PHASES
from refine_lab.score_metrics import indices
from return_lab import score as previous
from stage_lab.score import contact_history, scene
from unified_lab.arm_score import _scan
from . import risk, robot
from .score_protocol import (DESIGN, FALLBACK, FAMILIES, TERMS, TEST, changes, fallback,
                             interventions, last_push, outcomes, post_probe_contacts, second_scores,
                             sensitivity, shared_pending, targets, terminal, verify_cases, verify_schedule)


def review(search,plan,mode):
    h = plan['horizon']
    pool,choice = h['finalists'],h['selected']
    search['proposed'] = sum(level['proposed'] for level in h['levels'])
    relay = h.get('relay')
    if (relay is not None)!=(mode!='v46' and choice is not None):
        raise ValueError('Unexpected ranking record')
    if relay is None:
        if any('base_cost_m' in f for f in pool):
            raise ValueError('Disabled ranking must preserve the V46 pool')
        if mode!='v46':
            bids = [dict(body=f['body'],feasible=f['feasible'],first=f['commands'][0],
                         costs=dict.fromkeys((*TERMS,'base','full'),f['cost_m'])) for f in pool]
            search.update(review=bids,selected_index=None,prior_index=None,deployed=mode,issued=None)
            changes(search)
        return
    if relay['mode']!=mode or relay['rescued'] is not ('fallback' in plan):
        raise ValueError('Inconsistent policy or search origin')
    bids = []
    for f,r in zip(pool,relay['rows'],strict=True):
        price = f['base_cost_m']+sum(r[t] for t in TERMS.values())
        k = search['stroke']
        expected = (min(.005,.012*r['breach']+.00018*max(0.,r['drift_mm']-11.))
                    if k==1 and mode!='norisk' else 0.)
        if (not isclose(r['risk_m'],expected,abs_tol=1.e-12)
                or not -.0015<=r['world_m']<=.0015
                or not -.003<=r['handoff_m']<=.003 or not -.004<=r['learn_m']<=.004
                or (k!=3 and r['handoff_m']) or (k<3 and r['learn_m'])
                or not isclose(price,r['total_m'],abs_tol=1.e-10) or r['total_m']!=f['cost_m']
                or (mode in TERMS and r[TERMS[mode]]!=0.)
                or not 0.<=r['contact']<=1. or not 0.<=r['breach']<=1. or not 0.<=r['drift_mm']<=60.):
            raise ValueError('Incorrect score intervention or hazard prediction')
        costs = {m:f['cost_m']-r[t] for m,t in TERMS.items()}
        costs.update(base=f['base_cost_m'],full=f['cost_m'])
        bids.append(dict(body=f['body'],feasible=f['feasible'],first=f['commands'][0],costs=costs))
    search.update(review=bids,selected_index=choice,prior_index=relay['prior'],deployed=mode,
                  issued=plan['commands'][0],fees=relay['rows'][choice],rescued=relay['rescued'])
    changes(search)


def annotate(row,plans,mode,goal,archive,*,net,old):
    with np.load(archive,allow_pickle=False) as data:
        z = {k:data[k] for k in ('state','ticks','actions','observed','paddle','phase','contact','command_id')}
    ticks = z['ticks']
    row['actions'] = z['actions'].tolist()
    row['crossing'] = crossing(z,row['first_breach_tick'])
    centers = z['state'][ticks,0,:2].astype(float)
    row['after'] = {str(k):previous._checkpoint(row,plans,centers,goal,k) for k in previous.CHECKPOINTS}
    row['post_probe'] = contact_history(ticks,z['phase'],z['paddle'])
    row['probe'] = opening(plans[0] if plans else {},'v46',z)
    if row['probe']['executed']:
        hand = z['paddle'][:ticks[1]].astype(float)
        row['probe'].update(hand_ns=float(hand.sum()),early_ns=float(hand[z['phase'][:ticks[1]]<2].sum()))
    row['fallback'] = []
    for k,p in enumerate(plans):
        if not k and 'relay' in p.get('horizon',{}):
            raise ValueError('The opening probe must be unchanged')
        if 'fallback' in p:
            if k==0 or mode in ('v46','norescue') or p['fallback'] not in FALLBACK:
                raise ValueError('Forbidden fallback')
            row['fallback'].append(dict(push=k+1,reason=p['fallback'],issued=bool(p['commands']),
                                        ms=p['planning_ms'],initial_ticks=60*p['initial_evaluated']))
    for search in row['searches']:
        review(search,plans[search['stroke']],mode)
    row['second'] = row['second_probability'] = None
    if len(row['strokes'])<2:
        return
    plan = plans[1]
    h = plan['horizon']
    pool = h['finalists']
    obs = z['observed']
    args = (pool,obs[1],obs[0],goal,plan['estimated_friction'],plan['estimated_mass'])
    # Evaluate even V46 on the same features, without changing its command.
    estimate = risk.predict(net,*args)
    if mode!='v46':
        logged = [[r[k] for k in ('contact','breach','drift_mm')] for r in h['relay']['rows']]
        np.testing.assert_allclose(estimate,logged,rtol=0.,atol=1.e-7)
    j = h['selected']
    c,p,d = estimate[j].tolist()
    row['second_probability'] = p
    row['second'] = dict(contact=c,breach=p,drift_mm=d,v85=float(safety.predict(old,*args)[j]),
                         actual=impact.labels(z['contact'],z['state'],ticks))


def risk_gain(rows,draws):
    """Resample layouts, comparing two risk scores on each single issued action."""
    observed = [r['second'] for r in rows]
    values = np.array([((r['v85']-r['actual']['breach'])**2-(r['breach']-r['actual']['breach'])**2)
                       if r else 0. for r in observed])
    used = np.array([r is not None for r in observed])
    n = used[draws].sum(1)
    gain = values[draws].sum(1)[n>0]/n[n>0]
    return dict(actions=int(used.sum()),valid_draws=len(gain),
                improvement=float(values.sum()/used.sum()) if used.any() else None,
                ci95=common._interval(gain) if len(gain) else None)


def study(cases,modes):
    out = previous.study(cases,modes)
    out['impulse_review'] = impulse_review(cases,modes)
    draws = indices(cases)
    samples = {}
    for mode in modes:
        rows = [r[mode] for r in cases]
        info = out[mode]
        metrics.timings(info,rows)
        samples[mode] = cycle.latency(rows,draws)
        info['all_calls']['p95_ci95_ms'] = common._interval(samples[mode])
        info.update(call_types=cycle.partition(rows),outcomes=outcomes(rows),terminal=terminal(rows),
                    brier_gain=risk_gain(rows,draws),
                    second_push=second_scores(rows),fallback=fallback(rows),
                    last_push=last_push(rows),post_probe_contacts=post_probe_contacts(rows))
        info['work']['initial_rejected_ticks'] = info['fallback']['initial_ticks']
        info['work']['combined_rollout_ticks'] = (info['work']['overall']['rollout_ticks']
                                                 +info['fallback']['initial_ticks'])
        if mode!='v46':
            info['rerank'] = dict(overall=sensitivity(rows),
                                  by_push={str(k):sensitivity(rows,k) for k in range(2,6)})
    for a,b in combinations(modes,2):
        pair = out['paired'][f'{a}_vs_{b}']
        if (a,b)==('v46','full'):
            pair['interventions'] = interventions(cases)
        pair['both_pending'] = shared_pending(cases,a,b)
        t,u = out[a]['all_calls']['p95_ms'],out[b]['all_calls']['p95_ms']
        pair['all_calls_p95_ms'] = dict(improvement=t-u if t and u else None,
                                        ci95=common._interval(samples[a]-samples[b]))
    return out


def evaluate(src,block,split,*,partial=False,schedule=verify_schedule):
    src = Path(src)
    if split not in schedule(robot,block)[0]:
        raise ValueError('Unknown split')
    if (src/'failed.txt').exists() or (src/'complete.txt').read_text().strip()!='OK':
        raise ValueError('Capture is not complete')
    meta = read(src/'manifest.json')
    if tuple(meta['phases'])!=PHASES:
        raise ValueError('Unexpected schedule of arm phases')
    inferred = _scan(src/'scan.npz',meta['scan_sha256'])[2]
    assets = dict(policy=robot.POLICY,world=robot.WORLD,risk=robot.RISK)
    cases,modes,seed = common.collect(src,block,split,partial=partial,bench=robot,
        select=servo.select,extra=assets,annotate=bind(annotate,net=risk.load(),old=safety.load()))
    expected = {'manifest','scan'} | {f"{m}-{r['case']:03d}" for r in cases for m in modes}
    for ext,excluded in (('json','scan'),('npz','manifest')):
        if {p.stem for p in src.glob('*.'+ext)}!=expected-{excluded}:
            raise ValueError(f'Capture includes missing or unregistered {ext} files')
    return dict(**study(cases,modes),seed=seed,cases=cases,scene=scene(inferred,block,split,bench=robot))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def independent():
    counts = robot.independence()
    if counts['v92']!=120 or counts['v92_gate']!=12:
        raise ValueError('Incorrect independent counts')
    return counts


def summarize(studies):
    main = studies['paired']
    total = common.telemetry(studies,robot)
    rows = [r[m] for b in TEST for r in studies[b]['cases'] for m in DESIGN[b][2]]
    metrics.timings(total,rows)
    total['call_types'] = cycle.partition(rows)
    total['work']['initial_rejected_ticks'] = fallback(rows)['initial_ticks']
    total['work']['combined_rollout_ticks'] = (total['work']['overall']['rollout_ticks']
                                              +total['work']['initial_rejected_ticks'])
    return dict(layouts=main['layouts'],ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP,seed=SEED,v46=main['v46'],full=main['full'],
                paired=main['paired'],targets=targets(main['full'],main['v46']),
                impulse_review=main['impulse_review'],all_runs=total,unique_layouts=independent(),
                scenes={s:g['scene'] for s,g in main['cohorts'].items()})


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
