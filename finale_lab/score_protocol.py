"""V120 frozen schedules and recountable evidence for all-body tipping and joint searches."""
from collections import Counter
from math import isclose, isfinite

from continual_lab.score_report import p95
from rescue_lab import score_protocol as old
from reserve_lab.score_protocol import (FAMILIES,INTERVENTIONS,TEST,_early,changes,clocks,deadline,
    early,generation,policy,recovery,reference_uncertainty,release,roster,rotation_targets,
    second,stability,targets,tradeoff,tradeoffs,uncertainty)

BASELINE = ('v116','full')
CONTROLS = ('noreturn','notip','nospin','fixed','full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}
PHASES = ('approach','descend','push','lift','park','settle')


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V120 roster or ordering for {block}')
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
    """Map the physical controls to the corresponding inherited screening rule."""
    if mode not in (*CONTROLS,'v116'):
        raise ValueError('Unknown policy')
    return 'fixed' if mode=='fixed' else 'full'


def intervention(case):
    return old.intervention(dict(case,v46=case['v116']))


def _paired(fn,cases):
    result = fn([dict(c,v46=c['v116']) for c in cases])
    return {key:{k.replace('v46','v116'):v for k,v in row.items()} for key,row in result.items()}


def interventions(cases):
    return _paired(old.interventions,cases)


def paired_generation(cases):
    return _paired(old.paired_generation,cases)


def compare_live(study,mode,cases):
    """V116 and nospin use V115. All other modes use V119."""
    if mode in ('v116','nospin'):
        def reference(w):
            u = w['steps'][0]
            first = dict(radius_deg=u['radius_reference_deg'],tail_prob=u['tail_reference_prob'])
            return dict(w,steps=[first])
        cases = [dict(c,windows=[reference(w) for w in c['windows']]) for c in cases]
    return old.compare_live(study,mode,cases)


def tip(rows):
    """Tipping is diagnostic. Only final target distance and all-tick XY drift determine a pass."""
    marked,settled,first = [],[],Counter()
    for r in rows:
        q = r['tip']
        a,b = q['peak_deg'],q['end_deg']
        if len(a)!=3 or len(b)!=3 or any(not 0.<=x<=y<=180. for x,y in zip(b,a)):
            raise ValueError('Invalid tilt angles')
        for j in range(3):
            stroke_peak = max((p['tilt_deg'][j] for p in r['strokes']),default=b[j])
            if (not isclose(stroke_peak,a[j],abs_tol=1.e-8)
                    or (r['strokes'] and r['strokes'][-1]['settled_deg'][j]!=b[j])):
                raise ValueError('Tilt peaks disagree with recorded strokes')
        if max(b)>=45.:
            settled.append(r)
        crossing = q['first']
        if (crossing is not None)!=(max(a)>=45.):
            raise ValueError('Missing or spurious tip')
        if crossing is not None:
            k,j = crossing['push'],crossing['body']
            if (not 1<=k<=len(r['strokes']) or j not in range(3)
                    or not 1<=crossing['tick']<=r['physics_ticks'] or crossing['phase'] not in PHASES
                    or not 45.<=crossing['angle_deg']<=r['strokes'][k-1]['tilt_deg'][j]
                    or any(max(t['tilt_deg'])>=45. for t in r['strokes'][:k-1])
                    or not 0.<=crossing['drift_mm']<float('inf')
                    or not 0.<=crossing['neighbor_mm']<=r['peak_mm']+1.e-8
                    or (j and crossing['drift_mm']>crossing['neighbor_mm']+1.e-8)):
                raise ValueError('Invalid angle or displacement at first tip')
            marked.append(r)
            first[crossing['phase']] += 1
    return dict(tilted=len(marked),tilted_at_end=len(settled),
                tilted_passes=sum(r['success'] for r in marked),
                tilted_failures=sum(not r['success'] for r in marked),
                tilted_breaches=sum(r['peak_mm']>20. for r in marked),
                tilt_and_stop=sum(r['status']=='lost pose' for r in marked),
                pose_stops=sum(r['status']=='lost pose' for r in rows),
                target=sum(r['tip']['peak_deg'][0]>=45. for r in rows),
                neighbor=sum(max(r['tip']['peak_deg'][1:])>=45. for r in rows),
                first_phases=dict(first),
                passes_without_tip=sum(r['success'] and max(r['tip']['peak_deg'])<45. for r in rows),
                max_peak_deg=max(max(r['tip']['peak_deg']) for r in rows),
                max_end_deg=max(max(r['tip']['end_deg']) for r in rows))


def _pool120(pool,t,mode,remaining,short):
    joint = remaining==2 and mode!='noreturn' and not short
    value = remaining<=2 and mode!='noreturn'
    if (t['remaining']!=remaining or t['joint'] is not joint or t['value'] is not value
            or t['guard'] is not (mode!='notip')):
        raise ValueError('Incorrect V120 search control')
    children,parents = t['child_count'],t['parent_count']
    if (not 0<=parents<=5 or not parents<=children<=4*parents or (not joint and children)
            or (joint and sum(f['depth']==2 for f in pool)>min(children,2))):
        raise ValueError('Invalid two-contact expansion')
    for f in pool:
        a = f['finish120']
        if (not 0.<=a['tip']<=1. or not 0.<=a['tip_m']<=.0080000001
                or not abs(a['return_m'])<=.0060000001 or (mode=='notip' and a['tip_m'])):
            raise ValueError('Invalid terminal or tipping cost')
        probs = a['tilt_prob']
        if len(probs)!=3 or any(len(p)!=3 or not 0.<=p[2]<=p[1]<=p[0]<=1. for p in probs):
            raise ValueError('Invalid tilt odds')
        tail = max(.35*x+.65*y+3.*z for x,y,z in probs)
        risk = min(1.,max(0.,(tail-.0065)/.006))
        if (not isclose(a['tip'],risk,abs_tol=1.e-9)
                or not isclose(a['tip_m'],.008*risk*t['guard'],abs_tol=1.e-10)):
            raise ValueError('Incorrect tilt risk adjustment')
        predictions = [a[k] for k in ('success','return_value','miss_mm')]
        if value:
            if not all(v is not None and isfinite(v) for v in predictions) or not (
                    0.<=a['success']<=1. and a['miss_mm']>=0.):
                raise ValueError('Missing terminal forecast')
            utility = .90*(a['success']-.5)+.55*a['return_value']-.08*a['miss_mm']/15.
            if not isclose(a['return_m'],-.006*min(1.,max(-1.,utility)),abs_tol=1.e-10):
                raise ValueError('Incorrect terminal value adjustment')
        elif any(v is not None for v in predictions) or a['return_m']:
            raise ValueError('Unexpected terminal forecast')


def _terminal(s,mode):
    t = s.get('terminal120')
    if mode=='v116':
        if t is not None or any('finish120' in f for f in s['review']):
            raise ValueError('V120 prediction on V116')
        return
    if t is None:
        raise ValueError('Missing V120 metadata')
    retry = s.get('rescue')
    _pool120(s['review'],t,mode,5-s['stroke'],bool(retry and retry['retained']))
    if t['joint'] and s['cap']!=2:
        raise ValueError('Joint action search requires a two-push cap')
    if retry:
        p = retry['primary']
        _pool120(p['review'],p['terminal120'],mode,5-s['stroke'],False)
    for f in s['review']:
        if not 1<=f['depth']<=s['cap']:
            raise ValueError('Invalid review depth')
    if s['queue_length'] and s['review'][s['selected_index']]['depth']!=s['queue_length']:
        raise ValueError('Wrong selected queue depth')


def changed(s,term):
    """Remove one V120 cost from the retained feasible queues. The physical run stays fixed."""
    feasible = [f for f in s['review'] if f['feasible']]
    if not feasible or not s.get('terminal120'):
        return False
    best = min(feasible,key=lambda f:f['costs']['full']-f['finish120'][term])
    winner = s['review'][s['selected_index']]
    return (winner['body'],winner['first'])!=(best['body'],best['first'])


def terminal120(rows):
    """Credit a fourth-push plan for its first action only, then count actual replans."""
    all_calls = [(r,s) for r in rows for s in r['searches'] if s.get('terminal120')]
    sent = [(r,s) for r,s in all_calls if s['queue_length']]
    fourth = [(r,s) for r,s in all_calls if s['stroke']==3]
    def joint(s):
        h = s['rescue']['primary'] if s.get('rescue') else s
        return h['terminal120']['joint']
    calls = [(r,s) for r,s in fourth if joint(s)]
    reviews = [(s,f) for _,s in calls for f in old.primary(s) if f['depth']==2]
    used = [(r,s) for r,s in calls if s['queue_length']==2]
    for r,s in used:
        if len(s['continuation'])!=5 or not all(map(isfinite,s['continuation'])):
            raise ValueError('Missing second command of a joint queue')
    return dict(calls=len(all_calls),issued=len(sent),joint_calls=len(calls),
                paired_queues=len(reviews),paired_feasible=sum(f['feasible'] for _,f in reviews),
                joint_issued=len(used),joint_passed=sum(r['success'] for r,_ in used),
                joint_reached_fifth=sum(len(r['actions'])==5 for r,_ in used),
                joint_followed=sum(len(r['actions'])==5 and s['continuation']==r['actions'][4] for r,s in used),
                value_issued=sum(s['terminal120']['value'] for _,s in sent),
                risk_flags=sum(s['review'][s['selected_index']]['finish120']['tip']>=.15 for _,s in sent),
                changed={k:sum(changed(s,k) for _,s in sent) for k in ('return_m','tip_m')},
                p95_joint_ms=p95([s['planning_ms'] for _,s in calls]) if calls else None)


def validate_record(s,mode):
    legacy(mode)
    v = s['vector']
    if v['mode']!=('full' if mode=='v116' else mode):
        raise ValueError('Wrong recorded policy')
    q = s.get('reserve')
    if not q or q['protected'] is not True:
        raise ValueError('Missing V114 release protection')
    _terminal(s,mode)
    _early(s,mode,q)
    if q['protected'] and s['queue_length']:
        a = s.get('angular') or {}
        fast = (a.get('radius_deg',0.)>=24. or a.get('tail_prob',0.)>=.15
                or s['raw_first_peak_mm']>=14. or s['body'] or q['active'] or s.get('rescue'))
        if mode not in ('v116','notip'):
            winner = s['review'][s['selected_index']]['finish120']
            fast = fast or winner['tip']>=.15
        if s['requested_hz']!=(30. if fast else 15.):
            raise ValueError('Incorrect guarded cadence')


def screening(rows,mode):
    """Validate the V120 extension before rechecking V112 screening and retries."""
    key = legacy(mode)
    def convert(s):
        validate_record(s,mode)
        # The vector budget is the primary search's. A short retry can have a different cap.
        stage = s.get('rescue',{}).get('primary',{}).get('stage',s['stage'])
        return dict(s,stage=stage,vector=dict(s['vector'],mode=key))
    for row in rows:
        for s in row['searches']:
            frames = [f for f in row['servo'] if f['stroke']==s['stroke']]
            guard = s.get('reserve',{}).get('protected',False) and bool(s['queue_length'])
            if (any(f['hz']!=s['requested_hz'] for f in frames)
                    or any(f['lift'] for f in frames)!=guard):
                raise ValueError('Feedback cadence or release coverage')
    return old.screening([dict(r,searches=[convert(s) for s in r['searches']]) for r in rows],key)
