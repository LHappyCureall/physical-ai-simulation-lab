"""Fixed V96 test design and standard-library recount of interventions."""
from math import dist, isfinite, isclose
from statistics import mean, median

from cycle_lab.score_protocol import BASELINE, FAMILIES, TEST
from recovery_lab.score_protocol import outcomes, stability
from relay_lab.score_protocol import terminal
from stage_lab.score_protocol import last_push, post_probe_contacts, shared_pending


TERMS = dict(nolateral='lateral_m', noworld='world_m', nolearn='learn_m')
CONTROLS = ('noside', *TERMS, 'full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}
# Disabling side proposals changes the pool. Only the three cost terms
# can be removed offline on the exact set of recorded candidates.
INTERVENTIONS = ('base',*TERMS,'full')


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V96 roster or ordering for {block}')
    return families,modes,generate


def roster(block):
    families,n,_ = DESIGN[block]
    return [(s,i) for s in families for i in range(n)]


def verify_cases(study,block):
    expected = roster(block)
    modes = DESIGN[block][2]
    if (study['layouts']!=len(expected)
            or [(c['block'],c['split'],c['case']) for c in study['cases']]!=
               [(block,s,i) for s,i in expected]
            or any(set(c)!={'block','split','case',*modes} for c in study['cases'])):
        raise ValueError('Missing, reordered or extra cases')


def targets(full,baseline):
    clock = full['all_calls']
    if full['trials']!=baseline['trials']:
        raise ValueError('Unmatched trial denominators')
    return dict(success_rate=full['successes']/full['trials'],
                beats_paired_baseline=full['successes']>baseline['successes'],
                over_70_percent=10*full['successes']>7*full['trials'],
                no_more_breaches=full['breaches']<=baseline['breaches'],
                all_calls=clock['decisions'],all_calls_p95_ms=clock['p95_ms'],
                all_calls_p95_under_100_ms=clock['p95_under_100_ms'])


def winners(pool):
    allowed = []
    for i,f in enumerate(pool):
        u,c = f['first'],f['costs']
        if (type(f['feasible']) is not bool or type(f['body']) is not int or f['body'] not in range(3)
                or len(u)!=5 or not all(map(isfinite,u)) or set(c)!=set(INTERVENTIONS)
                or not all(map(isfinite,c.values()))):
            raise ValueError('Malformed review')
        if f['feasible']:
            allowed.append(i)
    return {m:min(allowed,key=lambda j:pool[j]['costs'][m],default=None) for m in INTERVENTIONS}


def changes(search):
    """Compare the deployed policy with subtracting one of its active terms."""
    pool = search['review']
    picks = winners(pool)
    j = picks['full']
    if (len(pool)!=search['verified'] or sum(f['feasible'] for f in pool)!=search['allowed']
            or j!=search['selected_index'] or picks['base']!=search['prior_index']
            or (j is None)!= (not search['queue_length'])):
        raise ValueError('Wrong winner or pool size')
    if j is None:
        if search['issued'] is not None:
            raise ValueError('Action on a rejected queue')
        return {}
    chosen = pool[j]
    if chosen['first']!=search['issued'] or chosen['body']!=search['body']:
        raise ValueError('Command differs from winning queue')
    return {m:dict(command=pool[k]['first']!=chosen['first'],queue=k!=j,
                   body=pool[k]['body']!=chosen['body']) for m,k in picks.items()}


def sensitivity(rows,push=None):
    records = [[changes(s) for s in r['searches'] if push is None or s['stroke']+1==push] for r in rows]
    applied = [a for group in records for a in group if a]
    changed = {m:dict(queues=sum(a[m]['queue'] for a in applied),
                      commands=sum(a[m]['command'] for a in applied),
                      bodies=sum(a[m]['body'] for a in applied),
                      layouts=sum(any(a and a[m]['command'] for a in group) for group in records))
               for m in INTERVENTIONS}
    return dict(searches=sum(map(len,records)),selected=len(applied),changed=changed)


def intervention(case):
    """Order the first local V96 override against the first recorded action difference."""
    baseline,trial = case['v46']['actions'],case['full']
    actions = trial['actions']
    stop = min(len(baseline),len(actions))+1 if len(baseline)!=len(actions) else None
    paired = list(zip(baseline,actions))
    if any(len(u)!=5 or not all(map(isfinite,u)) for u in baseline+actions):
        raise ValueError('Invalid action log')
    raw = next((j for j,(a,b) in enumerate(paired,1) if any(abs(x-y)>1e-7 for x,y in zip(a,b))),stop)
    # Two independent renders can already differ by micrometers on the unchanged probe.
    shifts = [1000*max(dist(a[:2],b[:2]),dist(a[2:4],b[2:4])) for a,b in paired]
    first = next((j for j,(a,b) in enumerate(paired,1)
                  if shifts[j-1]>=1. or abs(a[4]-b[4])*240>=1.-1.e-9),stop)
    overrides = [s['stroke']+1 for s in trial['searches'] if s['queue_length']
                 and changes(s)['base']['command']]
    overrides.extend(s['stroke']+1 for s in trial['searches'] if s['queue_length'] and s['fees']['side'])
    direct = min(overrides,default=None)
    if direct is None:
        timing = 'none'
    elif first is None:
        timing = 'same_commands'
    else:
        timing = 'earlier' if direct<first else 'later' if direct>first else 'same_push'
    return dict(first_difference=raw,first_mm_or_tick=first,opening_shift_mm=shifts[0] if shifts else None,
                first_override=direct,override_timing=timing)


def interventions(cases):
    """Descriptive timing only. A local rescore cannot substitute for a physical pair."""
    groups = {}
    for case in cases:
        result = intervention(case)
        relation = result['override_timing']
        if relation=='none' and result['first_mm_or_tick'] is None:
            relation = 'unchanged'
        counts = groups.setdefault(relation,dict(layouts=0,gained=0,lost=0))
        counts['layouts'] += 1
        a,b = case['v46']['success'],case['full']['success']
        counts['gained'] += int(b and not a)
        counts['lost'] += int(a and not b)
    return groups


def offset(row):
    """After two pushes, still safe but outside the 10 mm goal corridor."""
    return (len(row['strokes'])>=2 and row['strokes'][1]['cumulative_peak_mm']<=20.
            and abs(row['strokes'][1]['transverse_mm'])>10.)


def correction(row):
    """Use the last settled state after a stop, retaining all later drift failures."""
    if not offset(row):
        raise ValueError('Outside the lateral cohort')
    steps = row['strokes']
    initial = abs(steps[1]['transverse_mm'])
    third = abs(steps[min(len(steps)-1,2)]['transverse_mm'])
    final = abs(steps[-1]['transverse_mm'])
    return dict(start_mm=initial,by_third_mm=initial-third,by_end_mm=initial-final,
                dispatched_third=int(len(steps)>2),in_corridor_third=int(third<=10.),
                in_corridor_end=int(final<=10.),passed=int(row['success']),
                breach=int(row['peak_mm']>20.))


def matched_offset(cases,a,b):
    """Condition on both histories without assuming their post-push poses match."""
    group = [r for r in cases if offset(r[a]) and offset(r[b])]
    report = dict(layouts=len(group),keys=[[c['split'],c['case']] for c in group])
    for m in (a,b):
        metrics = [correction(c[m]) for c in group]
        report[m] = {k:(mean if k.endswith('_mm') else sum)(row[k] for row in metrics)
                     for k in (metrics[0] if metrics else {})}
    return report


def sideways(rows):
    """Track side proposals and errors where execution was still possible."""
    searches = [(r,s) for r in rows for s in r['searches'] if s['stroke']>=2]
    issued = [(r,s) for r,s in searches if s['queue_length']]
    side = [(r,s) for r,s in issued if s.get('fees',{}).get('side')]
    estimates = [(r,s) for r,s in issued if 'fees' in s]
    def across(r,k):
        return abs(r['strokes'][k]['transverse_mm'])
    def change(r,s):
        k = s['stroke']
        return across(r,k-1)-across(r,k)
    bad = [r for r in rows if len(r['strokes'])==5 and not r['success'] and r['peak_mm']<=20.]
    second = [r for r in rows if offset(r)]
    side_cases = [r for r in rows if any(s.get('fees',{}).get('side') for s in r['searches'])]
    def avg(xs):
        return mean(xs) if xs else None
    return dict(searches=len(searches),offered=sum(s['side_proposed'] for _,s in searches),
                pools=sum(s['side_proposed']>0 for _,s in searches),
                reviewed=sum(f['side'] for _,s in searches for f in s.get('review',[])),
                feasible=sum(f['side'] and f['feasible'] for _,s in searches for f in s.get('review',[])),
                used=len(side),used_layouts=len(side_cases),passes=sum(r['success'] for r in side_cases),
                breaches=sum(r['peak_mm']>20. for r in side_cases),
                reduced=sum(change(r,s)>0. for r,s in side),
                mean_reduction_mm=avg([change(r,s) for r,s in side]),
                safe_off_line_after_two=len(second),recovered=sum(r['success'] for r in second),
                breaches_after_offset=sum(r['peak_mm']>20. for r in second),
                safe_five_misses=len(bad),
                miss_lateral_gt10=[sum(across(r,k)>10. for r in bad) for k in range(5)],
                miss_median_mm=[median(across(r,k) for r in bad) if bad else None for k in range(5)],
                safe_five_short=sum(r['shortfall_mm']>10. for r in bad),
                predictions=len(estimates),
                prediction_mae_mm=avg([abs(s['fees']['lateral_mm']-across(r,s['stroke'])) for r,s in estimates]),
                nominal_mae_mm=avg([abs(s['nominal_mm']-across(r,s['stroke'])) for r,s in estimates]))


def compare_live(study,mode,cases):
    """Compare the recorded pre-action confidence against an independent replay.

    Only the first step is guaranteed to use the same command. Later pushes may
    differ when Franka replans after fresh RGB-D observations.
    """
    total = 0
    for source,forecast in zip(study['cases'],cases,strict=True):
        if any(source[k]!=forecast[k] for k in ('split','case')):
            raise ValueError('Wrong rollout for online confidence')
        accepted = [q for q in source[mode]['searches'] if q['queue_length']]
        for item,window in zip(accepted,forecast['windows'],strict=True):
            fees,r = item['fees'],window['steps'][0]
            required = mode!='noworld' and item['stroke']>=2 and item['allowed']>1
            if item['stroke']+1!=window['push']:
                raise ValueError('Shifted confidence window')
            for key in ('tail_prob','radius_deg'):
                a = fees[key]
                if ((a is not None)!=required or required and
                        not isclose(a,r[key],abs_tol=1.e-6,rel_tol=0.)):
                    raise ValueError('Online and replayed intervals disagree')
            total += int(required)
    return total


def uncertainty(cases):
    """Compute coverage and event probability error separately at every horizon."""
    result = {}
    for h in range(1,5):
        steps = [w['steps'][h-1] for c in cases for w in c['windows'] if len(w['steps'])>=h]
        for s in steps:
            if (not 0.<=s['tail_prob']<=1. or not 0.<=s['radius_deg']<=180.
                    or not 0.<=s['rotation_after_deg']<=180.00001):
                raise ValueError('Invalid prediction interval or rotation')
        def avg(xs):
            return mean(xs) if steps else None
        result[str(h)] = dict(n=len(steps),covered=sum(s['rotation_after_deg']<=s['radius_deg'] for s in steps),
             mean_radius_deg=avg(s['radius_deg'] for s in steps),
             extreme=sum(s['rotation_after_deg']>30. for s in steps),
             tail_brier=avg((s['tail_prob']-(s['rotation_after_deg']>30.))**2 for s in steps))
    return result
