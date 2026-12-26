"""Fixed V92 test design and standard-library recount of interventions."""
from math import dist, isfinite, isclose
from statistics import mean

from cycle_lab.score_protocol import BASELINE, FAMILIES, TEST
from terminal_lab.score_report import labels
from recovery_lab.score_protocol import outcomes, second_push, stability
from stage_lab.score_protocol import last_push, pending, post_probe_contacts, shared_pending


TERMS = dict(norisk='risk_m', noworld='world_m', nohandoff='handoff_m', nolearn='learn_m')
CONTROLS = (*TERMS, 'norescue', 'full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}
# Only score terms can be removed on a fixed pool. Skipping a fallback search
# changes the pool itself and must be tested by a physical execution.
INTERVENTIONS = ('base',*TERMS,'full')
FALLBACK = ('no admissible contact','no verified trajectory within drift limit')


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V92 roster or ordering for {block}')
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
                exceeds_66_of_108=108*full['successes']>66*full['trials'],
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
    """Order the first local V92 override against the first recorded action difference."""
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
    overrides.extend(a['push'] for a in trial['fallback'] if a['issued'])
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


def terminal(rows):
    """Compare all layouts after push four with the same layouts at the end."""
    items = [labels(r) for r in rows]
    due = [r for r in rows if pending(r)]
    hit = [r for r in due if r['after']['4']['best_queue_mm'] is not None
           and r['after']['4']['best_queue_mm']<=10.]
    return dict(**{k:sum(x[k] for x in items) for k in items[0]},
                pending=len(due),hit=len(hit),saved_with_hit=sum(r['success'] for r in hit),
                saved_without_hit=sum(r['success'] for r in due)-sum(r['success'] for r in hit))


def second_scores(rows):
    """The second push includes approach and settling. Drift includes both endpoints."""
    measured = []
    for r in rows:
        q = r['second']
        if (len(r['strokes'])<2)!=(q is None) or (q is None)!=(r['second_probability'] is None):
            raise ValueError('Missing or spurious second-push label')
        if q is None:
            continue
        label = q['actual']
        p = q['contact']
        if (q['breach']!=r['second_probability'] or not 0.<=p<=1. or not 0.<=q['drift_mm']<=60.
                or not 0.<=q['v85']<=1. or not isfinite(label['peak_impulse_Ns']) or label['peak_impulse_Ns']<0.
                or label['breach']!=(label['peak_mm']>20.)
                or not isclose(label['peak_mm'],r['strokes'][1]['peak_mm'],abs_tol=1.e-7)
                or label['first_breach']!=(label['breach'] and not label['prior_breach'])
                or label['contact']!=(label['peak_impulse_Ns']>1.e-7)):
            raise ValueError('Invalid contact or drift label')
        measured.append(q)
    summary = second_push(rows)
    def avg(values):
        return mean(values) if measured else None
    return dict(**summary,contacts=sum(t['actual']['contact'] for t in measured),
                contact_only=sum(t['actual']['contact'] and not t['actual']['breach'] for t in measured),
                first_breaches=sum(t['actual']['first_breach'] for t in measured),
                contact_brier=avg((t['contact']-t['actual']['contact'])**2 for t in measured),
                drift_mae_mm=avg(abs(t['drift_mm']-t['actual']['peak_mm']) for t in measured),
                prior_brier=avg((t['v85']-t['actual']['breach'])**2 for t in measured))


def fallback(rows):
    entries = [(r,a) for r in rows for a in r['fallback']]
    if any(len({a['push'] for a in r['fallback']})!=len(r['fallback']) for r in rows):
        raise ValueError('Repeated fallback attribution')
    for r,a in entries:
        k = a['push']-1
        if (type(a['initial_ticks']) is not int or a['initial_ticks']<0 or a['initial_ticks']%60
                or not 1<=k<len(r['planning_ms']) or a['reason'] not in FALLBACK
                or a['issued']!=(k<len(r['strokes'])) or a['ms']!=r['planning_ms'][k]):
            raise ValueError('Fallback attribution error')
    return dict(layouts=sum(bool(r['fallback']) for r in rows),attempts=len(entries),
                initial_ticks=sum(a['initial_ticks'] for _,a in entries),
                issued=sum(a['issued'] for _,a in entries),
                over_budget=sum(a['ms']>=100. for _,a in entries),
                passed=sum(bool(r['fallback']) and r['success'] for r in rows),
                breached=sum(bool(r['fallback']) and r['peak_mm']>20. for r in rows))
