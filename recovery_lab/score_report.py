"""Standard-library recount of V88 outcomes, hazard labels, interventions and forecasts."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
import json
from math import isclose
from pathlib import Path

from continual_lab.score_report import _require
from cycle_lab import score_report as cycle
from stage_lab import score_report as stage
from .score_protocol import (CONTROLS, DESIGN, GROUPS, INTERVENTIONS, approach, capacity, changes,
                             handoffs, outcomes, second_push, sensitivity, stability, targets, verify_cases)


def check(rows, summary):
    export = stage.check(rows,summary)
    _require(approach(rows)==summary['approach'],'clearance and hand contact')
    _require(outcomes(rows)==summary['outcomes'],'first crossing and early exit')
    _require(second_push(rows)==summary['second_push'],'second-push risk labels')
    for r,item in zip(rows,export,strict=True):
        event = r['crossing'] or {}
        item.update(first_drift_push=event.get('push'),first_drift_phase=event.get('phase'),
                    first_drift_tick=event.get('tick'),second_probability=r['second_probability'],
                    second_peak_mm=r['strokes'][1]['peak_mm'] if len(r['strokes'])>=2 else None)
    if 'generation' not in summary:
        return export
    _require(capacity(rows)==summary['capacity'],'capacity classification')
    _require(handoffs(rows)==summary['handoffs'],'handoff after four')
    _require(summary['handoffs']['pending']['layouts']==summary['last_push']['pending'],
             'all pending layouts')
    info = summary['rerank']
    _require(sensitivity(rows)==info['overall'],'fixed-pool choices')
    for k in range(2,6):
        _require(sensitivity(rows,k)==info['by_push'][str(k)],'fixed-pool choices by push')
    for row,item in zip(rows,export,strict=True):
        indexed = {s['stroke']+1:s for s in row['searches']}
        for k in range(2,6):
            search = indexed.get(k)
            effect = changes(search) if search else {}
            for variant in INTERVENTIONS:
                item[f'push_{k}_{variant}_changed'] = effect[variant]['command'] if effect else None
            for g in GROUPS:
                for key in ('rays','reviewed','feasible','selected'):
                    name = g+'_'+key
                    item[f'push_{k}_{name}'] = search[name] if search else None
            for key in ('safety_cost_m','recovery_cost_m','clearance_mm','residual_mm'):
                item[f'push_{k}_{key}'] = search['adjustments'][key] if effect else None
            if effect:
                _require(all(isclose(x,y,abs_tol=1.e-7)
                             for x,y in zip(search['issued'],row['actions'][k-1],strict=True)),
                         'issued command')
                _require(isclose(search['adjustments']['clearance_mm'],row['post_probe'][k-2]['gap_mm'],
                                 abs_tol=1.e-6),'clearance of chosen command')
                if k==2 and search['deployed']!='nosafe':
                    _require(isclose(search['adjustments']['hazard'],row['second_probability'],
                                     abs_tol=1.e-8),'dispatch hazard')
    return export


def block_report(block,data,totals):
    result = stage.block_report(block,data,totals,design=DESIGN,verify=verify_cases,checker=check)
    for mode in DESIGN[block][2]:
        if mode=='v46':
            continue
        for r in data['cases']:
            for s in r[mode]['searches']:
                _require(s['deployed']==mode,'deployed mode')
                for g in GROUPS:
                    n = s[g+'_rays']
                    _require(type(n) is int and n>=0,'proposal count')
                    _require(n>=s[g+'_reviewed']>=s[g+'_feasible']>=s[g+'_selected'],
                             'proposal survival')
                for group,disabled,term in (
                        ('safe',mode=='nosafe' or s['stroke']!=1,'safety_cost_m'),
                        ('recovery',mode=='norecover' or s['stroke']==1,'recovery_cost_m')):
                    if disabled:
                        _require(not s[group+'_rays'] and
                                 not (s['queue_length'] and s['adjustments'][term]),'disabled '+group)
    return result


def check_reference(main, forecasts):
    """Replace the solver column with V82 and independently recount the old-model comparison."""
    def substitute(step):
        prior = {key.replace('_reference_','_before_'):v for key,v in step.items() if '_reference_' in key}
        _require(len(prior)==3,'frozen V82 comparison')
        return dict(step,**prior)
    cases = [dict(c,windows=[dict(w,steps=[substitute(x) for x in w['steps']]) for w in c['windows']])
             for c in forecasts['cases']]
    return cycle.check_rollout(main,'full',dict(forecasts['reference'],cases=cases,
                                               matching_prefix=forecasts['matching_prefix']))


def report(root,csv=None):
    def load(key):
        return json.loads((root/'scores'/f'{key}.json').read_bytes())
    totals = Counter()
    main,controls = load('paired'),load('ablate')
    pairs = block_report('paired',main,totals)
    block_report('ablate',controls,totals)
    _require(dict(totals)==load('replay')['total'],'replay coverage')
    summary = load('summary')
    for key in ('v46','full','paired','impulse_review'):
        _require(main[key]==summary[key],key+' headline')
    _require(targets(main['full'])==summary['targets'],'V88 success and timing targets')
    forecasts = json.loads((root/'rollout.json').read_bytes())
    full = forecasts['paired']['full']
    _require(cycle.check_rollout(main,'full',full)==forecasts['targets'],'four-step targets')
    _require(check_reference(main,full)==forecasts['targets'],'V82 paired population')
    for mode in CONTROLS:
        cycle.check_rollout(controls,mode,forecasts['ablate'][mode])
    print('V88 targets',summary['targets'],forecasts['targets'])
    print('Stability',stability(full))
    print('First breaches and stops',main['full']['outcomes'])
    print('Second-push predictions',main['full']['second_push'])
    print('Recorded-command changes',main['full']['rerank']['overall']['changed'])
    if csv:
        with csv.open('x',encoding='utf8',newline='') as f:
            writer = DictWriter(f,fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    print(f"Checked {totals['trials']} executions and {totals['decisions']} calls")


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--csv',type=Path)
    report(**vars(cli.parse_args()))
