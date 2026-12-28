"""Audit V96 all-tick outcomes, lateral control and closed-loop actions."""
from argparse import ArgumentParser
from functools import partial as bind
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from budget_lab import score_metrics as metrics
from clearance_lab.score import opening
from cycle_lab import score as cycle
from cycle_lab.score_protocol import impulse_review
from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read
from recovery_lab.score import crossing, PHASES
from refine_lab.score_metrics import indices
from return_lab import score as previous
from stage_lab.score import contact_history, scene
from unified_lab.arm_score import _scan
from . import learn, robot
from .score_protocol import (DESIGN, FAMILIES, TERMS, TEST, changes,
                             interventions, last_push, outcomes, post_probe_contacts, sideways,
                             correction, matched_offset, offset,
                             sensitivity, shared_pending, targets, terminal, verify_cases, verify_schedule)


def review(search,plan,mode,*,world_from=3):
    h = plan['horizon']
    pool,choice = h['finalists'],h['selected']
    search['proposed'] = sum(level['proposed'] for level in h['levels'])
    extra = h.get('side_proposed',0)
    if (type(extra) is not int or extra<0 or (extra and (mode in ('v46','noside') or search['stroke']<2))):
        raise ValueError('Unexpected extra lateral proposal')
    search['side_proposed'] = extra
    if extra and (not h['levels'] or extra>h['levels'][0]['proposed']):
        raise ValueError('Extra proposal count exceeds the first search depth')
    for f in pool:
        side = f.get('side',False)
        if type(side) is not bool or (side and (not extra or f['body'])):
            raise ValueError('No matching source for the reviewed side push')
    rank = h.get('lateral')
    if (rank is not None)!=(mode!='v46' and choice is not None):
        raise ValueError('Missing or unexpected lateral ranking')
    if rank is None:
        if any('base_cost_m' in f for f in pool):
            raise ValueError('Unexpected rerank')
        if mode!='v46':
            bids = [dict(body=f['body'],feasible=f['feasible'],first=f['commands'][0],
                         side=f.get('side',False),costs=dict.fromkeys((*TERMS,'base','full'),f['cost_m'])) for f in pool]
            search.update(review=bids,selected_index=None,prior_index=None,deployed=mode,issued=None)
            changes(search)
        return
    if rank['mode']!=mode:
        raise ValueError('Recorded the wrong ranking policy')
    bids = []
    use_world = mode!='noworld' and search['stroke']+1>=world_from and sum(f['feasible'] for f in pool)>1
    for f,r in zip(pool,rank['rows'],strict=True):
        price = f['base_cost_m']+sum(r[t] for t in TERMS.values())
        if (not isclose(price,r['total_m'],abs_tol=1.e-12) or r['total_m']!=f['cost_m']
                or (mode in TERMS and r[TERMS[mode]]!=0.)
                or abs(r['lateral_m'])>learn.LATERAL or abs(r['learn_m'])>learn.RETURN
                or abs(r['world_m'])>.001 or r['side'] is not f.get('side',False)
                or (r['radius_deg'] is not None)!=(use_world and f['feasible'])):
            raise ValueError('Incorrect score intervention or proposal provenance')
        if search['stroke']==1:
            if r['lateral_mm'] is not None or r['return_value'] is not None or r['lateral_m'] or r['learn_m']:
                raise ValueError('Learned correction before push three')
        elif not (0.<=r['lateral_mm']<float('inf') and isfinite(r['return_value'])):
            raise ValueError('Missing lateral estimate')
        if r['radius_deg'] is None:
            if r['tail_prob'] is not None or r['world_m']:
                raise ValueError('Incomplete uncertainty record')
        elif (not use_world or not 0.<=r['tail_prob']<=1.
              or not 0.<=r['radius_deg']<=180.):
            raise ValueError('Invalid world-model decision')
        costs = {m:f['cost_m']-r[t] for m,t in TERMS.items()}
        costs.update(base=f['base_cost_m'],full=f['cost_m'])
        bids.append(dict(body=f['body'],feasible=f['feasible'],first=f['commands'][0],
                         side=r['side'],costs=costs))
    search.update(review=bids,selected_index=choice,prior_index=rank['prior'],deployed=mode,
                  issued=plan['commands'][0],fees=rank['rows'][choice])
    changes(search)


def annotate(row,plans,mode,goal,archive,*,net,inspect=None):
    """Read the common telemetry once. A successor can audit its own extra ranking layer."""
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
    row.update(fallback=[],second=None,second_probability=None)
    if any('fallback' in p for p in plans) or (plans and 'lateral' in plans[0].get('horizon',{})):
        raise ValueError('Unexpected retry or modified opening')
    obs = z['observed']
    for s in row['searches']:
        k = s['stroke']
        p = plans[k]
        if inspect is None:
            review(s,p,mode)
        else:
            inspect(s,p,mode,obs,goal)
        if mode=='v46' or k<2 or not s['queue_length']:
            continue
        h = p['horizon']
        pool = h['finalists']
        fees,errors,returns = learn.predict(net,pool,obs[k],obs[0],goal,5-k,
                                        p['estimated_friction'],p['estimated_mass'],diagnostics=True)
        for m,name,values in [('nolateral','lateral_m',fees[:,0]),('nolearn','learn_m',fees[:,1]),
                              (None,'lateral_mm',errors),(None,'return_value',returns)]:
            logged = [r[name] for r in h['lateral']['rows']]
            np.testing.assert_allclose(logged,0. if h['lateral']['mode']==m else values,atol=1.e-7,rtol=0.)
        _,across = learn.frame(obs[0],goal)
        predicted = np.asarray(pool[h['selected']]['path'][0][0][:2])
        s['nominal_mm'] = float(1000*abs((predicted-goal)@across))


def offset_effect(cases,a,b,draws):
    """Resample the original paired layouts and then apply the same common mask."""
    keep = np.array([offset(c[a]) and offset(c[b]) for c in cases],bool)
    counts = keep[draws].sum(1)
    effect = dict(valid_draws=int((counts>0).sum()))
    if keep.any():
        rows = [(correction(c[a]),correction(c[b])) if use else None
                for c,use in zip(cases,keep,strict=True)]
        for field in ('by_third_mm','by_end_mm','passed','breach'):
            d = np.asarray([r[1][field]-r[0][field] if r else 0. for r in rows])
            rep = d[draws].sum(1)[counts>0]/counts[counts>0]
            effect[field] = dict(difference=float(d[keep].mean()),ci95=common._interval(rep))
    return effect


def study(cases,modes,*,sensitivity=sensitivity,interventions=interventions):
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
                    lateral=sideways(rows),
                    last_push=last_push(rows),post_probe_contacts=post_probe_contacts(rows))

        if mode!='v46':
            info['rerank'] = dict(overall=sensitivity(rows),
                                  by_push={str(k):sensitivity(rows,k) for k in range(2,6)})
    for a,b in combinations(modes,2):
        pair = out['paired'][f'{a}_vs_{b}']
        if (a,b)==('v46','full'):
            pair['interventions'] = interventions(cases)
        pair['both_pending'] = shared_pending(cases,a,b)
        pair['common_offset'] = matched_offset(cases,a,b)
        pair['offset_effect'] = offset_effect(cases,a,b,draws)
        t,u = out[a]['all_calls']['p95_ms'],out[b]['all_calls']['p95_ms']
        pair['all_calls_p95_ms'] = dict(improvement=t-u if t and u else None,
                                        ci95=common._interval(samples[a]-samples[b]))
    return out


def evaluate(src,block,split,*,partial=False,schedule=verify_schedule,bench=robot,
             measure=study,inspect=None,extra=None,select=servo.select):
    src = Path(src)
    if split not in schedule(bench,block)[0]:
        raise ValueError('Unknown split')
    if (src/'failed.txt').exists() or (src/'complete.txt').read_text().strip()!='OK':
        raise ValueError('Capture is not complete')
    meta = read(src/'manifest.json')
    if tuple(meta['phases'])!=PHASES:
        raise ValueError('Unexpected schedule of arm phases')
    inferred = _scan(src/'scan.npz',meta['scan_sha256'])[2]
    assets = dict(policy=bench.POLICY,world=bench.WORLD,frozen=bench.FROZEN,**(extra or {}))
    if inspect is None:
        inspect = bind(annotate,net=learn.load())
    cases,modes,seed = common.collect(src,block,split,partial=partial,bench=bench,
        select=select,extra=assets,annotate=inspect)
    expected = {'manifest','scan'} | {f"{m}-{r['case']:03d}" for r in cases for m in modes}
    for ext,excluded in (('json','scan'),('npz','manifest')):
        if {p.stem for p in src.glob('*.'+ext)}!=expected-{excluded}:
            raise ValueError(f'Capture includes missing or unregistered {ext} files')
    return dict(**measure(cases,modes),seed=seed,cases=cases,scene=scene(inferred,block,split,bench=bench))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def independent():
    counts = robot.independence()
    if counts['v96']!=120 or counts['v96_gate']!=12:
        raise ValueError('Incorrect independent counts')
    return counts


def summarize(studies,*,bench=robot,design=DESIGN,counts=independent,baseline='v46',target_fn=targets):
    main = studies['paired']
    total = common.telemetry(studies,bench)
    rows = [r[m] for b in TEST for r in studies[b]['cases'] for m in design[b][2]]
    metrics.timings(total,rows)
    total['call_types'] = cycle.partition(rows)
    return dict(layouts=main['layouts'],ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP,seed=SEED,**{baseline:main[baseline]},full=main['full'],
                paired=main['paired'],targets=target_fn(main['full'],main[baseline]),
                impulse_review=main['impulse_review'],all_runs=total,unique_layouts=counts(),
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
