"""Frozen V88 design, action-level diagnostics and offline audit definitions."""
from math import isclose, isfinite
from statistics import mean

from bound_lab.score_protocol import approach, capacity, handoffs
from cycle_lab.score_protocol import BASELINE, FAMILIES, TEST, targets as earlier_targets
from stage_lab.score_protocol import pending

CONTROLS = ('nosafe','noworld','nolearn','norecover','full')
DESIGN = {'paired': (FAMILIES,27,BASELINE), 'ablate': (FAMILIES,3,CONTROLS)}
INTERVENTIONS = (*CONTROLS,'v82')
GROUPS = ('safe','recovery')
COSTS = ('safety_cost_m','recovery_cost_m')


def verify_schedule(bench, block):
    families, n, order = DESIGN[block]
    modes, splits, generate = bench.protocol(block)
    if (tuple(bench.FAMILIES) != families or tuple(modes) != order or tuple(splits) != families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError('Unexpected V88 schedule or ordering')
    return families, order, generate


def roster(block):
    families, n, _ = DESIGN[block]
    return [(s,i) for s in families for i in range(n)]


def verify_cases(study, block):
    expected = roster(block)
    if (study['layouts'] != len(expected)
            or [(r['block'],r['split'],r['case']) for r in study['cases']] !=
               [(block,s,i) for s,i in expected]
            or any(m not in r for r in study['cases'] for m in DESIGN[block][2])):
        raise ValueError('Missing, shuffled or duplicated V88 cases')


def targets(full):
    info = earlier_targets(full)
    del info['at_least_65_percent'], info['at_least_70_percent']
    return dict(info, at_least_50_percent=2*full['successes']>=full['trials'],
                at_least_55_percent=100*full['successes']>=55*full['trials'])


def winners(pool):
    """Use unchanged eligibility and stable tie ordering in every rescore."""
    feasible = []
    for i,f in enumerate(pool):
        if (type(f['feasible']) is not bool or type(f['body']) is not int or f['body'] not in range(3)
                or len(f['first'])!=5 or not all(map(isfinite, f['first']))
                or set(f['costs'])!=set(INTERVENTIONS) or not all(map(isfinite, f['costs'].values()))):
            raise ValueError('Malformed V88 fixed-pool record')
        if f['feasible']:
            feasible.append(i)
    return {m:min(feasible, key=lambda i:pool[i]['costs'][m], default=None) for m in INTERVENTIONS}


def changes(search):
    pool = search['review']
    picks = winners(pool)
    j = picks[search['deployed']]
    if (len(pool)!=search['verified'] or sum(f['feasible'] for f in pool)!=search['allowed']
            or j!=search['selected_index'] or (j is None)!= (not search['queue_length'])):
        raise ValueError('Invalid feasible count or winning queue')
    if j is None:
        if search['issued'] is not None:
            raise ValueError('Command issued after rejection')
        return {}
    selected = pool[j]
    if selected['first']!=search['issued'] or selected['body']!=search['selected_body']:
        raise ValueError('Chosen plan disagrees with command')
    return {m:dict(queue=i!=j, command=pool[i]['first']!=selected['first'],
                   body=pool[i]['body']!=selected['body']) for m,i in picks.items()}


def sensitivity(rows, push=None):
    groups = [[s for s in r['searches'] if push is None or s['stroke']+1==push] for r in rows]
    groups_of_effects = [[changes(s) for s in group] for group in groups]
    searches = [s for group in groups for s in group]
    actions = [a for group in groups_of_effects for a in group if a]
    changed = {m:dict(queues=sum(a[m]['queue'] for a in actions),
                      commands=sum(a[m]['command'] for a in actions),
                      bodies=sum(a[m]['body'] for a in actions),
                      layouts=sum(any(a[m]['command'] for a in group if a) for group in groups_of_effects))
               for m in INTERVENTIONS}
    counts = {'unsafe_removed':sum(s['unsafe_removed'] for s in searches)}
    for group in ('drive',*GROUPS):
        for key in ('rays','reviewed','feasible','selected'):
            field = group+'_'+key
            counts[field] = sum(s[field] for s in searches)
        counts[group+'_layouts'] = sum(any(s[group+'_selected'] for s in batch) for batch in groups)
    return dict(searches=len(searches), selected=len(actions), layouts=sum(any(g) for g in groups_of_effects),
                changed=changed, **counts)


def outcomes(rows):
    """One exclusive class per episode. Count only the first >20 mm crossing."""
    names = ('pass','breach','clean_stop','clean_budget','tracking')
    counts = dict.fromkeys(names,0)
    danger = [dict(at_risk=0,first=0) for _ in range(5)]
    phases = {}
    for row in rows:
        high = 0.
        first = None
        for k,stroke in enumerate(row['strokes']):
            if high<=20.:
                danger[k]['at_risk'] += 1
            peak = stroke['peak_mm']
            if not isfinite(peak) or peak<0.:
                raise ValueError('Invalid physical displacement')
            if high<=20.<peak:
                first = k+1
                danger[k]['first'] += 1
            high = max(high,peak)
            if not isclose(high,stroke['cumulative_peak_mm'],abs_tol=1.e-7):
                raise ValueError('Inconsistent peak from reset')
        event = row['crossing']
        if (not isclose(high,row['peak_mm'],abs_tol=1.e-7)
                or (row['success'] != (high<=20. and row['final_mm']<=10.))
                or (event is None)!=(first is None) or (first is None)!=(row['first_breach_tick'] is None)):
            raise ValueError('Incorrect V88 outcome or first breach')
        if event is not None:
            if event['push']!=first or event['tick']!=row['first_breach_tick']:
                raise ValueError('Wrong first-breach action or tick')
            phases[event['phase']] = phases.get(event['phase'],0)+1
            label = 'breach'
        elif row['success']:
            label = 'pass'
        elif row['status']=='budget':
            label = 'clean_budget'
        elif row['status']=='planner stop':
            label = 'clean_stop'
        elif row['status']=='lost pose':
            label = 'tracking'
        else:
            raise ValueError('Unknown termination')
        counts[label] += 1
    return dict(counts=counts, by_push=danger, phases=phases)


def second_push(rows):
    """Risk label includes every physics tick of push two, including its endpoints."""
    labels = []
    for r in rows:
        if len(r['strokes'])<2:
            continue
        s, = (s for s in r['searches'] if s['stroke']==1)
        p = r['second_probability']
        high = r['strokes'][1]['peak_mm']
        if not isfinite(p) or not 0.<=p<=1. or not isclose(high,s['measured_peak_mm'],abs_tol=1.e-7):
            raise ValueError('Invalid second-push prediction or physical label')
        labels.append((p, high>20.))

    def group(data):
        return dict(n=len(data), breaches=sum(y for _,y in data),
                    predicted=mean(p for p,_ in data) if data else None,
                    observed=mean(int(y) for _,y in data) if data else None,
                    brier=mean((p-y)**2 for p,y in data) if data else None)
    bins = [group([(p,y) for p,y in labels if min(int(p*5),4)==j]) for j in range(5)]
    return dict(**group(labels), bins=bins,
                above_threshold=sum(p>=.20 for p,y in labels),
                caught=sum(p>=.20 and y for p,y in labels),
                missed=sum(p<.20 and y for p,y in labels))


def stability(primary):
    """Test the frozen 30-window confidence gate. Report family means separately."""
    four = primary['all']['4']
    groups = {s:[] for s in FAMILIES}
    for case in primary['cases']:
        for w in case['windows']:
            if len(w['steps'])==4:
                groups[case['split']].append(w['steps'][3]['rotation_after_deg'])
    n = sum(len(v) for v in groups.values())
    if n!=four['windows']:
        raise ValueError('Four-step coverage mismatch')
    means = {s:mean(v) if v else None for s,v in groups.items()}
    bounds = four['rotation_deg']['after_ci95'] if n else None
    if n and (not bounds or len(bounds)!=2 or not all(map(isfinite,bounds))
              or not 0.<=bounds[0]<=bounds[1]<=180.000001):
        raise ValueError('Invalid SO(3) bootstrap interval')
    enough = all(v is not None for v in means.values())
    stable = bool(n>=30 and bounds[1]<10.)
    return dict(layouts={s:len(v) for s,v in groups.items()}, means_deg=means, pooled_ci95=bounds,
                all_families_represented=enough, stable_under_10_deg=stable)
