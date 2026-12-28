"""V116 frozen schedules, paired interventions and independent release diagnostics."""
from collections import Counter
from math import isclose, isfinite
from statistics import quantiles

from continual_lab.score_report import p95
from cycle_lab.score_protocol import call_types, orientation_targets
from rescue_lab import score_protocol as old
from rescue_lab.score_protocol import (FAMILIES,INTERVENTIONS,TEST,changes,generation,
    policy,recovery,reference_uncertainty,roster,second,stability,tradeoff,tradeoffs,uncertainty)

BASELINE = ('v112','full')
CONTROLS = ('noearly','nolift','norisk','fixed','full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}


def targets(full,baseline):
    clock = full['all_calls']
    if full['trials']!=baseline['trials']:
        raise ValueError('Unmatched denominators')
    return dict(success_rate=full['successes']/full['trials'],
                beats_paired_baseline=full['successes']>baseline['successes'],
                over_75_percent=4*full['successes']>3*full['trials'],
                no_more_breaches=full['breaches']<=baseline['breaches'],
                all_calls=clock['decisions'],all_calls_p95_ms=clock['p95_ms'],
                all_calls_p95_under_80_ms=clock['p95_ms']<80.)


def clocks(data,rows):
    """Original wall times grouped by invocation, action number and search stage."""
    calls = [pair for row in rows for pair in call_types(row)]
    searches = [s for row in rows for s in row['searches']]
    yield data['all_calls'],[ms for _,ms in calls]
    yield data['post_probe'],[ms for tag,ms in calls if tag!='probe']
    for tag,d in data['call_types'].items():
        yield d,[ms for kind,ms in calls if tag==kind]
    for d in (data,data['work']['overall']):
        yield d['search'],[s['planning_ms'] for s in searches]
    for k,d in data['work']['by_push'].items():
        yield d['search'],[s['planning_ms'] for s in searches if s['stroke']+1==int(k)]
    for stage,d in data.get('stages',{}).items():
        yield d['search'],[s['planning_ms'] for s in searches if s['stage']==stage]


def deadline(times):
    under = sum(ms<80. for ms in times)
    return dict(under_80_ms=under,at_least_80_ms=len(times)-under,
                p95_under_80_ms=p95(times)<80. if times else None)


def rotation_targets(four):
    info = orientation_targets(four)
    n = four['windows']
    upper = four['rotation_deg']['after_ci95'][1] if n else None
    info.update(upper_ci95_deg=upper,stable_under_10_deg=bool(n>=30 and upper<10.))
    return info


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V116 roster or ordering for {block}')
    return families,modes,generate


def verify_cases(study,block):
    expected = roster(block)
    modes = DESIGN[block][2]
    if (study['layouts']!=len(expected)
            or [(c['block'],c['split'],c['case']) for c in study['cases']]!=
               [(block,s,i) for s,i in expected]
            or any(set(c)!={'block','split','case',*modes} for c in study['cases'])):
        raise ValueError('Missing, reordered or extra cases')


def legacy(mode):
    """Only the angular and fixed-budget interventions modify the V112 screen."""
    if mode not in (*CONTROLS,'v112'):
        raise ValueError('Unknown policy')
    return mode if mode in ('fixed','norisk') else 'full'


def intervention(case):
    return old.intervention(dict(case,v46=case['v112']))


def _paired(fn,cases):
    result = fn([dict(c,v46=c['v112']) for c in cases])
    return {key:{k.replace('v46','v112'):v for k,v in row.items()} for key,row in result.items()}


def interventions(cases):
    return _paired(old.interventions,cases)


def paired_generation(cases):
    return _paired(old.paired_generation,cases)


def compare_live(study,mode,cases):
    """V112 commands use the V111 reference. Every V116 arm uses V115."""
    if mode=='v112':
        def reference(w):
            u = w['steps'][0]
            first = dict(radius_deg=u['radius_reference_deg'],tail_prob=u['tail_reference_prob'])
            return dict(w,steps=[first])
        cases = [dict(c,windows=[reference(w) for w in c['windows']]) for c in cases]
    return old.compare_live(study,mode,cases)


def _early(s,mode,q):
    estimate = q['reach']
    if (estimate is not None)!=(s['stroke'] in (2,3) and mode!='noearly'):
        raise ValueError('Wrong timing for remaining-budget prediction')
    if estimate is not None and (
            set(estimate)!={'success','shortfall_mm','progress_mm','urgency'}
            or not all(map(isfinite,estimate.values())) or estimate['shortfall_mm']<0.
            or not 0.<=estimate['success']<=1. or not 0.<=estimate['urgency']<=1.):
        raise ValueError('Invalid remaining-budget forecast')
    active = estimate is not None and (estimate['urgency']>=.40 or estimate['shortfall_mm']>=6.)
    v,added = s['vector'],q['candidates']
    start = v['candidates']-len(added)
    if (q['active'] is not active or type(q['offered']) is not int or type(q['kept']) is not int
            or start<0 or q['offered']!=len(added) or (not active and added)
            or any(len(u)!=5 or not all(map(isfinite,u)) for u in added)
            or len(set(map(tuple,added)))!=len(added)):
        raise ValueError('Unexpected proactive search')
    kept = {tuple(added[i-start]) for i in v['indices'] if i>=start}
    if len(kept)!=q['kept']:
        raise ValueError('Wrong number of retained proactive proposals')
    for f in old.primary(s):
        expected = not f['body'] and tuple(f['first']) in kept
        if f['early'] is not expected:
            raise ValueError('Wrong proactive contact attribution')
    if s.get('rescue',{}).get('retained') and any(f['early'] for f in s['review']):
        raise ValueError('A retry cannot select a discarded proactive contact')
    used = bool(s['queue_length'] and s['review'][s['selected_index']]['early'])
    if q['selected'] is not used:
        raise ValueError('Wrong issued proactive command')


def validate_record(s,mode):
    legacy(mode)
    v = s['vector']
    if v['mode']!=('full' if mode=='v112' else mode):
        raise ValueError('Wrong recorded policy')
    q = s.get('reserve')
    if mode=='v112':
        if q is not None or any(f.get('early') for f in old.primary(s)):
            raise ValueError('New contacts on V112 baseline')
        return
    if not q or q['protected'] is not (mode!='nolift'):
        raise ValueError('Incorrect lift intervention')
    _early(s,mode,q)
    if q['protected'] and s['queue_length']:
        a = s.get('angular') or {}
        fast = (a.get('radius_deg',0.)>=24. or a.get('tail_prob',0.)>=.15
                or s['raw_first_peak_mm']>=14. or s['body'] or q['active'] or s.get('rescue'))
        if s['requested_hz']!=(30. if fast else 15.):
            raise ValueError('Incorrect guarded cadence')


def screening(rows,mode):
    """Check V116 records, then reuse the complete V112 screening and retry audit."""
    key = legacy(mode)
    def convert(s):
        validate_record(s,mode)
        return dict(s,vector=dict(s['vector'],mode=key))
    for row in rows:
        for s in row['searches']:
            frames = [f for f in row['servo'] if f['stroke']==s['stroke']]
            guard = s.get('reserve',{}).get('protected',False) and bool(s['queue_length'])
            if (any(f['hz']!=s['requested_hz'] for f in frames)
                    or any(f['lift'] for f in frames)!=guard):
                raise ValueError('Feedback cadence or release coverage')
    return old.screening([dict(r,searches=[convert(s) for s in r['searches']]) for r in rows],key)


def release(rows):
    """Phase peaks include the state after each tick, not before its command."""
    first,grew,all_frames = Counter(),[],[]
    for row in rows:
        peak = 0.
        crossing = None
        for k,p in enumerate(row['strokes']):
            a,b,c = (p[key] for key in ('through_push_mm','lift_mm','after_lift_mm'))
            if not (all(0.<=x<float('inf') for x in (a,b,c)) and
                    isclose(max(a,b,c),p['peak_mm'],abs_tol=1.e-8)):
                raise ValueError('Phase peaks disagree with stroke')
            if k:
                grew.append(max(0.,b-a))
            if crossing is None and max(a,b,c)>20.:
                crossing = (k+1,'before' if a>20. else 'lift' if b>20. else 'after')
            peak = max(peak,a,b,c)
        event = row['crossing']
        if event:
            phase = event['phase']
            first[phase] += 1
            actual = (event['push'],'lift' if phase=='lift' else 'after' if phase in ('park','settle') else 'before')
        else:
            actual = None
        if actual!=crossing or not isclose(peak,row['peak_mm'],abs_tol=1.e-8):
            raise ValueError('First breach or peak does not match measured phases')
        all_frames.extend(row['servo'])
    if any(not 0.<=f['change_mm']<=20.00002 or f['changed'] is not (f['change_mm']>1.e-6)
           for f in all_frames):
        raise ValueError('Invalid servo setpoint change')
    lifted = [f for f in all_frames if f['lift']]
    tail = quantiles(grew,n=20,method='inclusive')[-1] if len(grew)>1 else next(iter(grew),None)
    return dict(first_breaches=dict(first),feedback=len(all_frames),lift_frames=len(lifted),
                fast_frames=sum(f['hz']==30. for f in all_frames),
                lift_at_30_hz=sum(f['hz']==30. for f in lifted),
                lift_changed=sum(f['changed'] for f in lifted),post_probe=len(grew),
                growth_over_1_mm=sum(y>1. for y in grew),growth_p95_mm=tail if grew else None)


def early(rows):
    calls = [(r,s) for r in rows for s in r['searches'] if (s.get('reserve') or {}).get('active')]
    selected = [(r,s) for r,s in calls if s['reserve']['selected']]
    active = [r for r in rows if any((s.get('reserve') or {}).get('active') for s in r['searches'])]
    used = [r for r in active if any(s['reserve']['selected'] for s in r['searches'])]
    return dict(layouts=len(active),used=len(used),passed=sum(r['success'] for r in used),
                breaches=sum(r['peak_mm']>20. for r in used),calls=len(calls),issued=len(selected),
                proposed=sum(s['reserve']['offered'] for _,s in calls),
                kept=sum(s['reserve']['kept'] for _,s in calls),
                reviewed=sum(f['early'] for _,s in calls for f in old.primary(s)),
                feasible=sum(f['early'] and f['feasible'] for _,s in calls for f in old.primary(s)),
                p95_ms=p95([s['planning_ms'] for _,s in calls]) if calls else None,
                by_push={str(k+1):dict(calls=sum(s['stroke']==k for _,s in calls),
                                issued=sum(s['stroke']==k for _,s in selected)) for k in (2,3)})
