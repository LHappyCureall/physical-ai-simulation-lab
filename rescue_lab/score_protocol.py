"""V112 frozen schedules and diagnostics independent of the robot runtime."""
from math import fsum, isclose, isfinite
from statistics import median

from continual_lab.score_report import p95
from tandem_lab.score_protocol import (BASELINE, FAMILIES, INTERVENTIONS, TEST, changes,
    compare_live as compare_ranking, intervention, interventions, joint, opportunity, reference_uncertainty, roster,
    second, sensitivity, stability, targets, tradeoff, tradeoffs, uncertainty, winners)
from vector_lab.score_protocol import generation as previous_generation

CONTROLS = ('norecovery','nolearn','norisk','fixed','full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V112 roster or ordering for {block}')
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
    """Map each physical intervention to its retained V100 ranking mode."""
    return 'v46' if mode=='v46' else 'noworld' if mode=='norisk' else 'full'


def _budget(s,v,mode):
    """Recompute the admission and budget rule, including its empty-pool exception."""
    if type(v['uncertain']) is not bool or type(v['cautious']) is not bool:
        raise ValueError('Expected binary risk flags')
    support,cutoff = v['support'],v['cutoff']
    conventional = v['candidates']-v['generated']
    if s['stroke']==1:
        if (any(type(x) is not float or not 0.<=x<=1. for x in (support,cutoff)) or v['cautious']):
            raise ValueError('Invalid second-push support or inherited risk')
        restore = mode!='nolearn' and conventional>0 and support<cutoff
    else:
        if support is not None or cutoff is not None or v['generated']:
            raise ValueError('Unexpected admission decision after second push')
        restore = False
    if v['fallback'] is not restore:
        raise ValueError('Wrong support decision')
    regular = 28+8*v['uncertain']+8*(s['stage']=='finish')+6*v['cautious']
    return (40 if mode=='fixed' else regular)+8*restore


def _risk(s):
    a = s.get('angular')
    return a is not None and (a['radius_deg']>=20. or a['tail_prob']>=.15)


def _warning(s,mode):
    a = s.get('angular')
    if not s['queue_length'] or mode=='norisk':
        if a is not None:
            raise ValueError('Unexpected angular feedback')
        return
    q = s['fees']
    source = 'single' if s['allowed']==1 else 'shortcut' if q['world_skipped'] else 'ranked'
    if (not a or a['source']!=source or not 0.<=a['radius_deg']<=180. or not 0.<=a['tail_prob']<=1.):
        raise ValueError('Invalid chosen-action warning')
    for key in ('radius_deg','tail_prob'):
        if source=='ranked':
            if q[key] is None or not isclose(a[key],q[key],abs_tol=1.e-6,rel_tol=0.):
                raise ValueError('Winner and ranking forecasts differ')
        elif q[key] is not None:
            raise ValueError('Unexpected angular ranking term')


def compare_live(study,mode,cases):
    """Check ranking forecasts and the separate winner forecast, including skipped fees."""
    compare_ranking({**study,'cases':[dict(c,**{policy(mode):c[mode]}) for c in study['cases']]},
                    policy(mode),cases)
    count = 0
    for case,rec in zip(study['cases'],cases,strict=True):
        accepted = [s for s in case[mode]['searches'] if s['queue_length']]
        for s,w in zip(accepted,rec['windows'],strict=True):
            _warning(s,mode)
            a = s.get('angular')
            if a:
                if any(not isclose(a[key],w['steps'][0][key],abs_tol=1.e-6,rel_tol=0.)
                       for key in ('radius_deg','tail_prob')):
                    raise ValueError('Live chosen-action forecast differs from the independent rollout')
                count += 1
    return count


def primary(s):
    rescue = s.get('rescue')
    return rescue['primary']['review'] if rescue else s['review']


def _recovery(s,mode):
    retry = s.get('rescue')
    if not retry:
        if mode!='norecovery' and not s['allowed']:
            raise ValueError('Missing recovery after primary rejection')
        return
    if (mode=='norecovery' or type(retry['proposed']) is not int or type(retry['retained']) is not int
            or retry['proposed']<0 or retry['retained']!=min(16,retry['proposed'])
            or retry['success'] is not bool(s['queue_length'])):
        raise ValueError('Unexpected recovery attempt or outcome')
    p = retry['primary']
    if (any(f['feasible'] is not False or not 20.<f['peak_mm']<float('inf') for f in p['review'])
            or p['solver']['ticks']<=0 or p['solver']['ticks']%60):
        raise ValueError('Recovery without a rejected initial pool')
    if retry['retained']:
        if (s['queue_length']>1 or len(s['review'])>5 or
                any(f['generated'] or f['body']!=0 for f in s['review'])):
            raise ValueError('Recovery changed body or used a generated contact')
    elif s['queue_length'] or any(q[k]!=r[k] for q,r in zip(s['review'],p['review'],strict=True)
                                  for k in ('first','body','generated','feasible')):
        raise ValueError('A recovery without candidates changed the rejected pool')


def validate_record(s,mode):
    """Count an action as generated only if its exact command and body survived screening."""
    if mode=='v46':
        if any(k in s for k in ('vector','review','angular','rescue')):
            raise ValueError('Unexpected screening record on the baseline')
        return
    if s['deployed']!=policy(mode) or mode not in CONTROLS:
        raise ValueError('Wrong control')
    v = s['vector']
    if (v['mode']!=mode or v['device'] not in ('cuda','cpu') or v['adaptive'] is not (mode!='fixed')
            or v['hypotheses']!=5 or type(v['allow_neighbor']) is not bool):
        raise ValueError('Invalid proposal mode or device')
    if any(type(v[k]) is not int or v[k]<0 for k in ('generated','kept','cap','candidates','retained','hypotheses')):
        raise ValueError('Invalid batch size')
    expected_cap = _budget(s,v,mode)
    if (v['cap']!=expected_cap or v['retained']!=min(v['candidates'],v['cap'])
            or v['kept']>v['retained'] or v['generated']>v['candidates']):
        raise ValueError('Candidate count outside budget')
    ix,cost = v['indices'],v['scores_mm']
    if (len(ix)!=v['retained'] or sorted(set(ix))!=ix
            or any(type(i) is not int or not 0<=i<v['candidates'] for i in ix)
            or len(cost)!=v['candidates'] or not all(map(isfinite,cost))):
        raise ValueError('Invalid prescreen batch or retained indices')
    proposed = v['proposals']
    if v['generated']!=len(proposed) or len(proposed)>16:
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
    _warning(s,mode)
    _recovery(s,mode)
    for f in primary(s):
        actual = (f['body'],tuple(f['first'])) in kept
        if f['generated'] is not actual:
            raise ValueError('Wrong contact provenance after refinement')
    used = bool(s['queue_length'] and s['review'][s['selected_index']]['generated'])
    if v['selected'] is not used or (s['queue_length'] and s['fees']['generated'] is not used):
        raise ValueError('Wrong source for issued command')


def generation(row):
    """Expansion does not remove the learned contacts from this search."""
    s = second(row)
    if s and s.get('rescue'):
        return 'rescued'
    return previous_generation(row)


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
        moved = cautious = False
        for s in r['searches']:
            validate_record(s,mode)
            if mode!='v46' and s['vector']['allow_neighbor'] is moved:
                raise ValueError('Neighbor history mismatch')
            if mode!='v46' and s['vector']['cautious'] is not cautious:
                raise ValueError('Wrong previous angular risk')
            moved |= bool(s['queue_length'] and s['body'])
            cautious = _risk(s)
    if mode=='v46':
        return None
    def measure(items):
        data = [s['vector'] for _,s in items]
        issued = [(r,s) for r,s in items if s['vector']['selected']]
        reviewed = [f for _,s in items for f in primary(s) if f['generated']]
        neighbors = [q for v in data for q in v['proposals'] if q['body']!=0]
        gaps = []
        for _,s in issued:
            substitutes = [f['costs']['full'] for f in s['review'] if f['feasible'] and not f['generated']]
            if substitutes:
                gaps.append(1000*(min(substitutes)-s['fees']['total_m']))
        expanded = [s for _,s in items if s['vector']['fallback']]
        admitted = [(v['support'],int(any(f['generated'] and f['feasible'] for f in primary(s))))
                    for (_,s),v in zip(items,data) if v['support'] is not None]
        caps = sorted(set(v['cap'] for v in data))
        timings = {str(n):p95([s['planning_ms'] for _,s in items if s['vector']['cap']==n])
                   for n in caps}
        return dict(calls=len(items),issued=sum(bool(s['queue_length']) for _,s in items),
                    cuda=sum(v['device']=='cuda' for v in data),
                    uncertain=sum(v['uncertain'] for v in data),p95_ms=timings,
                    cautious=sum(v['cautious'] for v in data),
                    expanded=sum(v['cautious'] and v['adaptive'] for v in data),
                    extra_retained=sum(max(0,v['retained']-v['cap']+6) for v in data
                                       if v['cautious'] and v['adaptive']),
                    fallback=len(expanded),support_extra=sum(max(0,s['vector']['retained']-s['vector']['cap']+8)
                                                            for s in expanded),
                    fallback_p95_ms=p95([s['planning_ms'] for s in expanded]) if expanded else None,
                    warnings={q:sum((s.get('angular') or {}).get('source')==q for _,s in items)
                              for q in ('ranked','single','shortcut')},
                    admitted=len(admitted),supported=sum(y for _,y in admitted),
                    admitted_brier=fsum((p-y)*(p-y) for p,y in admitted)/len(admitted) if admitted else None,
                    caps={str(n):sum(v['cap']==n for v in data) for n in caps},
                    **{k:sum(v[k] for v in data) for k in ('candidates','retained','generated','kept')},
                    proposed_calls=sum(v['generated']>0 for v in data),
                    retained_calls=sum(v['kept']>0 for v in data),
                    neighbor_proposals=len(neighbors),neighbor_kept=sum(q['kept'] for q in neighbors),
                    neighbor_feasible=sum(f['body']!=0 and f['feasible'] for f in reviewed),
                    reviewed=len(reviewed),feasible=sum(f['feasible'] for f in reviewed),
                    feasible_calls=sum(any(f['generated'] and f['feasible'] for f in primary(s)) for _,s in items),
                    selected=len(issued),neighbor=sum(s['body']!=0 for _,s in issued),
                    reranked=sum(changes(s)['base']['command'] for _,s in issued),
                    passes=sum(r['success'] for r,_ in issued),breaches=sum(r['peak_mm']>20. for r,_ in issued),
                    alternative=len(gaps),median_gap_mm=median(gaps) if gaps else None)
    return dict(all=measure(records),
                by_push={str(k):measure([(r,s) for r,s in records if s['stroke']==k-1]) for k in range(2,6)})


def recovery(rows):
    """Separate retries, executed commands and final joint successes."""
    calls = [(r,s,s['rescue']) for r in rows for s in r['searches'] if s.get('rescue')]
    attempted = [r for r in rows if any(s.get('rescue') for s in r['searches'])]
    moved = [r for r in attempted if any(s.get('rescue') and s['queue_length'] for s in r['searches'])]
    declined = [r for r in rows if any(not s['queue_length'] for s in r['searches'])]
    # The ordinary per-search telemetry describes the last pool only. Include
    # discarded primary work once, and only when there was a replacement pool.
    discarded = sum(t['primary']['solver']['ticks'] for _,_,t in calls if t['retained'])
    work = sum(s['solver']['ticks'] for r in rows for s in r['searches'])
    return dict(layouts=len(attempted),continued=len(moved),passed=sum(r['success'] for r in moved),
                breaches=sum(r['peak_mm']>20. for r in moved),stops=len(declined),
                calls=len(calls),issued=sum(t['success'] for _,_,t in calls),
                proposed=sum(t['proposed'] for _,_,t in calls),retained=sum(t['retained'] for _,_,t in calls),
                added_solver_ticks=discarded,all_search_solver_ticks=work+discarded,
                retry_solver_ticks=sum(s['solver']['ticks'] for _,s,t in calls if t['retained']),
                retry_verified=sum(s['verified'] for _,s,t in calls if t['retained']),
                p95_ms=p95([s['planning_ms'] for _,s,_ in calls]) if calls else None,
                by_push={str(k+1):dict(calls=sum(s['stroke']==k for _,s,_ in calls),
                    issued=sum(t['success'] for _,s,t in calls if s['stroke']==k)) for k in range(1,5)})
