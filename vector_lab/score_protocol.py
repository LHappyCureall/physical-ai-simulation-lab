"""V104 frozen schedules and diagnostics independent of the robot runtime."""
from math import isfinite
from statistics import median

from continual_lab.score_report import p95
from tandem_lab.score_protocol import (BASELINE, FAMILIES, INTERVENTIONS, TEST, changes,
    compare_live, intervention, interventions, joint, opportunity, reference_uncertainty, roster,
    second, sensitivity, stability, targets, tradeoff, tradeoffs, uncertainty, winners)

CONTROLS = ('nogen','norl','noworld','fixed','full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V104 roster or ordering for {block}')
    return families,modes,generate


def verify_cases(study,block):
    expected = roster(block)
    modes = DESIGN[block][2]
    if (study['layouts']!=len(expected)
            or [(c['block'],c['split'],c['case']) for c in study['cases']]!=
               [(block,s,i) for s,i in expected]
            or any(set(c)!={'block','split','case',*modes} for c in study['cases'])):
        raise ValueError('Missing, reordered or extra cases')


def policy(mode):
    """Only noworld alters V100 ranking. The other controls alter its inputs."""
    return mode if mode in ('v46','noworld') else 'full'


def validate_record(s,mode):
    """Count an action as generated only if its exact command and body survived screening."""
    if mode=='v46':
        if 'vector' in s or 'review' in s:
            raise ValueError('Unexpected screening record on the baseline')
        return
    if s['deployed']!=mode or mode not in CONTROLS:
        raise ValueError('Wrong control')
    v = s['vector']
    if (v['mode']!=mode or v['device'] not in ('cuda','cpu') or v['adaptive'] is not (mode!='fixed')
            or v['hypotheses']!=5 or type(v['allow_neighbor']) is not bool):
        raise ValueError('Invalid proposal mode or device')
    if any(type(v[k]) is not int or v[k]<0 for k in ('generated','kept','cap','candidates','retained','hypotheses')):
        raise ValueError('Invalid batch size')
    if type(v['uncertain']) is not bool:
        raise ValueError('Expected difficulty flag')
    expected_cap = 28+8*v['uncertain']+8*(s['stage']=='finish') if v['adaptive'] else 40
    if (v['cap']!=expected_cap or v['retained']!=min(v['candidates'],v['cap'])
            or v['kept']>v['retained'] or v['generated']>v['candidates']):
        raise ValueError('Candidate count outside budget')
    ix,cost = v['indices'],v['scores_mm']
    if (len(ix)!=v['retained'] or sorted(set(ix))!=ix
            or any(type(i) is not int or not 0<=i<v['candidates'] for i in ix)
            or len(cost)!=v['candidates'] or not all(map(isfinite,cost))):
        raise ValueError('Invalid prescreen batch or retained indices')
    proposed = v['proposals']
    if (v['generated']!=len(proposed) or len(proposed)>16
            or (proposed and (s['stroke']!=1 or mode=='nogen'))):
        raise ValueError('Unexpected learned contacts')
    offered,kept = set(),set()
    for i,row in enumerate(proposed,v['candidates']-v['generated']):
        u,j = row['command'],row['body']
        key = j,tuple(u)
        if (row['kept'] is not (i in ix) or type(j) is not int or j not in range(3)
                or (j and not v['allow_neighbor']) or len(u)!=5 or not all(map(isfinite,u))
                or key in offered):
            raise ValueError('Duplicate or invalid generated contact')
        offered.add(key)
        if row['kept']:
            kept.add(key)
    if v['kept']!=len(kept):
        raise ValueError('Retained proposal count')
    for f in s['review']:
        actual = (f['body'],tuple(f['first'])) in kept
        if f['generated'] is not actual:
            raise ValueError('Wrong contact provenance after refinement')
    used = bool(s['queue_length'] and s['review'][s['selected_index']]['generated'])
    if v['selected'] is not used or (s['queue_length'] and s['fees']['generated'] is not used):
        raise ValueError('Wrong source for issued command')


def generation(row):
    """Separate command provenance from a change on the same verified pool."""
    s = second(row)
    if not s:
        return 'no_second'
    v = s['vector']
    if v['selected']:
        return 'selected'
    if any(f['generated'] and f['feasible'] for f in s['review']):
        return 'alternative'
    if v['kept']:
        return 'kept'
    return 'discarded' if v['generated'] else 'none'


def paired_generation(cases):
    groups = {}
    for row in cases:
        a,b = row['v46'],row['full']
        item = groups.setdefault(generation(b),dict(layouts=0,gained=0,lost=0,v46=0,full=0,
                                                   v46_breaches=0,full_breaches=0))
        item['layouts'] += 1
        item['gained'] += int(b['success'] and not a['success'])
        item['lost'] += int(a['success'] and not b['success'])
        item['v46'] += int(a['success'])
        item['full'] += int(b['success'])
        item['v46_breaches'] += int(a['peak_mm']>20.)
        item['full_breaches'] += int(b['peak_mm']>20.)
    return groups


def screening(rows,mode):
    """Total proposals are unique within a call. Reviewed queues can share one first action."""
    records = [(r,s) for r in rows for s in r['searches']]
    for r in rows:
        moved = False
        for s in r['searches']:
            validate_record(s,mode)
            if mode!='v46' and s['vector']['allow_neighbor'] is moved:
                raise ValueError('Neighbor history mismatch')
            moved |= bool(s['queue_length'] and s['body'])
    if mode=='v46':
        return None
    def measure(items):
        data = [s['vector'] for _,s in items]
        issued = [(r,s) for r,s in items if s['vector']['selected']]
        reviewed = [f for _,s in items for f in s['review'] if f['generated']]
        neighbors = [q for v in data for q in v['proposals'] if q['body']!=0]
        gaps = []
        for _,s in issued:
            substitutes = [f['costs']['full'] for f in s['review'] if f['feasible'] and not f['generated']]
            if substitutes:
                gaps.append(1000*(min(substitutes)-s['fees']['total_m']))
        caps = sorted(set(v['cap'] for v in data))
        timings = {str(n):p95([s['planning_ms'] for _,s in items if s['vector']['cap']==n])
                   for n in caps}
        return dict(calls=len(items),issued=sum(bool(s['queue_length']) for _,s in items),
                    cuda=sum(v['device']=='cuda' for v in data),
                    uncertain=sum(v['uncertain'] for v in data),p95_ms=timings,
                    caps={str(n):sum(v['cap']==n for v in data) for n in caps},
                    **{k:sum(v[k] for v in data) for k in ('candidates','retained','generated','kept')},
                    proposed_calls=sum(v['generated']>0 for v in data),
                    retained_calls=sum(v['kept']>0 for v in data),
                    neighbor_proposals=len(neighbors),neighbor_kept=sum(q['kept'] for q in neighbors),
                    neighbor_feasible=sum(f['body']!=0 and f['feasible'] for f in reviewed),
                    reviewed=len(reviewed),feasible=sum(f['feasible'] for f in reviewed),
                    feasible_calls=sum(any(f['generated'] and f['feasible'] for f in s['review']) for _,s in items),
                    selected=len(issued),neighbor=sum(s['body']!=0 for _,s in issued),
                    reranked=sum(changes(s)['base']['command'] for _,s in issued),
                    passes=sum(r['success'] for r,_ in issued),breaches=sum(r['peak_mm']>20. for r,_ in issued),
                    alternative=len(gaps),median_gap_mm=median(gaps) if gaps else None)
    return dict(all=measure(records),
                by_push={str(k):measure([(r,s) for r,s in records if s['stroke']==k-1]) for k in range(2,6)})
