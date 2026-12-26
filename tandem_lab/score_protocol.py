"""V100 frozen schedules and standard-library checks for action and forecast evidence."""
from math import dist, isclose, isfinite
from statistics import mean

from lateral_lab.score_protocol import (BASELINE, FAMILIES, TEST, roster, stability,
                                        targets, uncertainty, sideways)

CONTROLS = ('nosecond','nojoint','noworld','nolearn','full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}
INTERVENTIONS = ('base','prior',*CONTROLS)
OUTCOMES = ('abs_longitudinal_mm','abs_transverse_mm','peak_mm')


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V100 roster or ordering for {block}')
    return families,modes,generate


def verify_cases(study,block):
    expected = roster(block)
    modes = DESIGN[block][2]
    if (study['layouts']!=len(expected)
            or [(c['block'],c['split'],c['case']) for c in study['cases']]!=
               [(block,s,i) for s,i in expected]
            or any(set(c)!={'block','split','case',*modes} for c in study['cases'])):
        raise ValueError('Missing, reordered or extra cases')


def world_active(mode,stroke,allowed,skipped=False):
    return mode!='noworld' and not (stroke==1 and mode=='nosecond') and allowed>1 and not skipped


def inference(rows):
    """Count eligibility and actual use separately for every search stage."""
    result = {}
    for k in range(1,5):
        selected = [s for r in rows for s in r['searches'] if s['stroke']==k and 'fees' in s]
        eligible = [s for s in selected if world_active(s['deployed'],k,s['allowed'])]
        skipped = sum(s['fees']['world_skipped'] for s in selected)
        used = sum(s['fees']['radius_deg'] is not None for s in selected)
        if used+skipped!=len(eligible):
            raise ValueError('Inconsistent V98 invocation counts')
        result[str(k+1)] = dict(selected=len(selected),eligible=len(eligible),used=used,skipped=skipped)
    return result


def prices(base,r,k):
    """Remove one intervention, holding the original reviewed queues fixed."""
    full = r['total_m']
    return dict(base=base,prior=r['prior_m'],full=full,nosecond=base if k==1 else full,
                nojoint=full-(r['joint_m']+r['geometry_m']+r['spill_m']),
                noworld=full-r['world_m'],nolearn=full-r['value_m'])


def winners(pool):
    valid = []
    for i,f in enumerate(pool):
        c,u = f['costs'],f['first']
        if (type(f['feasible']) is not bool or type(f['body']) is not int or f['body'] not in range(3)
                or len(u)!=5 or not all(map(isfinite,u)) or set(c)!=set(INTERVENTIONS)
                or not all(map(isfinite,c.values()))):
            raise ValueError('Malformed review')
        if f['feasible']:
            valid.append(i)
    return {m:min(valid,key=lambda i:pool[i]['costs'][m],default=None) for m in INTERVENTIONS}


def changes(s):
    pool = s['review']
    picks = winners(pool)
    j = picks['full']
    if (len(pool)!=s['verified'] or sum(f['feasible'] for f in pool)!=s['allowed']
            or j!=s['selected_index'] or picks['base']!=s['prior_index']
            or picks['prior']!=s['tandem_index'] or (j is None)!= (not s['queue_length'])):
        raise ValueError('Wrong winner or pool size')
    if j is None:
        if s['issued'] is not None:
            raise ValueError('Action on rejected alternatives')
        return {}
    if pool[j]['first']!=s['issued'] or pool[j]['body']!=s['body']:
        raise ValueError('Command did not match the selected queue')
    return {m:dict(command=pool[i]['first']!=s['issued'],queue=i!=j,body=pool[i]['body']!=s['body'])
            for m,i in picks.items()}


def sensitivity(rows,push=None):
    items = [[changes(s) for s in r['searches'] if push is None or s['stroke']+1==push] for r in rows]
    used = [a for group in items for a in group if a]
    changed = {m:dict(queues=sum(a[m]['queue'] for a in used),
                      commands=sum(a[m]['command'] for a in used),
                      bodies=sum(a[m]['body'] for a in used),
                      layouts=sum(any(a and a[m]['command'] for a in group) for group in items))
               for m in INTERVENTIONS}
    return dict(searches=sum(map(len,items)),selected=len(used),changed=changed)


def second(row):
    """Only executed second pushes have a forecast and a subsequent physical outcome."""
    s = next((s for s in row['searches'] if s['stroke']==1 and s['queue_length']),None)
    if (s is not None)!=(len(row['actions'])>=2):
        raise ValueError('Unmatched second command')
    return s


def opportunity(s):
    """Can the recorded cost range close the gap to a *different* first command?"""
    if not s or 'review' not in s:
        return dict(unique_commands=None,both_bodies=None,base_gap_mm=None,adjustment_span_mm=None)
    rows = [f for f in s['review'] if f['feasible']]
    best = min(rows,key=lambda f:f['costs']['base'])
    gaps = [f['costs']['base']-best['costs']['base'] for f in rows if f['first']!=best['first']]
    adjustments = [f['costs']['full']-f['costs']['base'] for f in rows]
    return dict(unique_commands=len({tuple(f['first']) for f in rows}),
                both_bodies=len({bool(f['body']) for f in rows})==2,
                base_gap_mm=1000*min(gaps) if gaps else None,
                adjustment_span_mm=1000*(max(adjustments)-min(adjustments)))


def intervention(case):
    """Compare a fixed-pool second decision to the two separately executed trajectories."""
    a,b = case['v46'],case['full']
    s = second(b)
    tag = changes(s) if s else {}
    aa,bb = a['actions'],b['actions']
    common = list(zip(aa,bb))
    def mm(u,v):
        return 1000*max(dist(u[:2],v[:2]),dist(u[2:4],v[2:4]))
    first = next((i for i,(x,y) in enumerate(common,1)
                  if mm(x,y)>=1. or abs(x[4]-y[4])*240>=1.-1.e-9),
                 len(common)+1 if len(aa)!=len(bb) else None)
    return dict(first_mm_or_tick=first,second_shift_mm=mm(*common[1]) if len(common)>1 else None,
                changed_second=tag['base']['command'] if s else False,
                changed_body=tag['base']['body'] if s else False,
                changed_after_prior=tag['prior']['command'] if s else False,
                distinct_second=bool(len(common)>1 and (mm(*common[1])>=1. or
                                    abs(aa[1][4]-bb[1][4])*240>=1.-1.e-9)))


def interventions(cases):
    """Descriptive cohorts, including disagreements where fixed-pool ranking did not change."""
    tags = [intervention(r) for r in cases]
    result = {}
    for key in ('changed_second','changed_body','changed_after_prior','distinct_second','both','neither'):
        def member(t):
            if key=='both':
                return t['changed_second'] and t['distinct_second']
            if key=='neither':
                return not (t['changed_second'] or t['distinct_second'])
            return t[key]
        group = [r for r,t in zip(cases,tags) if member(t)]
        result[key] = dict(layouts=len(group),gained=sum(r['full']['success'] and not r['v46']['success'] for r in group),
                           lost=sum(r['v46']['success'] and not r['full']['success'] for r in group),
                           **{m:dict(passes=sum(r[m]['success'] for r in group),
                                     breaches=sum(r[m]['peak_mm']>20. for r in group)) for m in BASELINE})
    return result


def actual_return(row):
    """Rebuild the discounted label after the probe solely from settled distances and peak drift."""
    miss = [s['miss_mm'] for s in row['strokes']]
    if len(miss)<2:
        raise ValueError('No second push')
    terminal = 1. if row['success'] else -.30-min(.45,.008*max(0.,miss[-1]-10.))
    terminal -= .55*(row['peak_mm']>20.)
    penalty = sum(w*min(2.,row[k]/20.) for w,k in zip((.08,.10,.08),OUTCOMES))
    value = (terminal-penalty)*.94**(len(miss)-2)
    for i,(a,b) in enumerate(zip(miss,miss[1:])):
        value += .94**i*(.18*max(-1.,min(1.,(a-b)/60.))-.035)
    return value


def joint(rows):
    """All final outcomes are retained, including stops and path-limit failures."""
    issued = [(r,s) for r in rows if (s:=second(r))]
    predicted = [(r,s['fees']['forecast']) for r,s in issued if 'fees' in s]
    n = len(predicted)
    def avg(xs):
        return mean(xs) if n else None
    for r,forecast in predicted:
        if (len(forecast)!=5 or not all(map(isfinite,forecast)) or
                not 0.<=forecast[0]<=1. or min(forecast[1:4])<0.):
            raise ValueError('Invalid long-horizon forecast')
    return dict(trials=len(rows),executed=len(issued),predicted=n,
                mean_mm={k:mean(r[k] for r in rows) for k in OUTCOMES},
                within_goal=sum(r['final_mm']<=10. for r in rows),
                goal_breaches=sum(r['final_mm']<=10. and r['peak_mm']>20. for r in rows),
                after_neighbor=sum(s['body']!=0 for _,s in issued),
                observed_rate=avg(int(r['success']) for r,_ in predicted),
                predicted_rate=avg(y[0] for _,y in predicted),
                brier=avg((y[0]-int(r['success']))**2 for r,y in predicted),
                mean_return=avg(actual_return(r) for r,_ in predicted),
                return_mae=avg(abs(y[4]-actual_return(r)) for r,y in predicted),
                mae_mm={k:avg(abs(y[j]-r[k]) for r,y in predicted) for j,k in enumerate(OUTCOMES,1)})


def tradeoff(a,b):
    """Count changes of at least 1 mm on the two unsigned goal errors and peak drift."""
    d = [a[key]-b[key] for key in OUTCOMES]
    if max(d)>=1.:
        return 'mixed' if min(d)<=-1. else 'better'
    return 'worse' if min(d)<=-1. else 'within'


def tradeoffs(cases,a,b):
    totals = {k:dict(layouts=0,gained=0,lost=0) for k in ('better','worse','mixed','within')}
    for c in cases:
        x,y = c[a],c[b]
        entry = totals[tradeoff(x,y)]
        entry['layouts'] += 1
        entry['gained'] += int(y['success'] and not x['success'])
        entry['lost'] += int(x['success'] and not y['success'])
    return totals


def compare_live(study,mode,cases):
    total = 0
    for r,c in zip(study['cases'],cases,strict=True):
        if (r['split'],r['case'])!=(c['split'],c['case']):
            raise ValueError('Wrong forecast case')
        accepted = [s for s in r[mode]['searches'] if s['queue_length']]
        for s,w in zip(accepted,c['windows'],strict=True):
            if w['push']!=s['stroke']+1:
                raise ValueError('Shifted command')
            required = world_active(mode,s['stroke'],s['allowed'],s['fees']['world_skipped'])
            for key in ('radius_deg','tail_prob'):
                value = s['fees'][key]
                if ((value is not None)!=required or required and
                        not isclose(value,w['steps'][0][key],abs_tol=1.e-6,rel_tol=0.)):
                    raise ValueError('Live V98 confidence differs from reconstructed first step')
            total += int(required)
    return total


def reference_uncertainty(cases):
    """Use V95's own forecast error to evaluate its intervals and event probabilities."""
    def prior(t):
        return dict(radius_deg=t['radius_reference_deg'],tail_prob=t['tail_reference_prob'],
                    rotation_after_deg=t['rotation_reference_deg'])
    return uncertainty([dict(windows=[dict(steps=[prior(t) for t in w['steps']])
                                      for w in c['windows']]) for c in cases])
