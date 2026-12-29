"""V124 audit for the early contact cost, feedback changes and actual drift."""
from math import isclose, isfinite
from statistics import mean

from continual_lab.score_report import discordant
from rescue_lab import score_protocol as old
from finale_lab import score_protocol as prior
from finale_lab.score_protocol import (
    FAMILIES, INTERVENTIONS, TEST, PHASES, changed, changes, clocks, deadline, early, generation,
    policy, recovery, reference_uncertainty, release, rotation_targets, second, stability,
    targets, terminal120, tip, tradeoff, tradeoffs, uncertainty)

BASELINE = ('v120','full')
CONTROLS = ('noearly','nopair','nospin','fixed','full')
DESIGN = {'gate': (FAMILIES,3,BASELINE), 'paired': (FAMILIES,27,BASELINE),
          'ablate': (FAMILIES,3,CONTROLS)}


def roster(block):
    families,n,_ = DESIGN[block]
    return [(s,i) for s in families for i in range(n)]


def verify_schedule(bench,block):
    families,n,modes = DESIGN[block]
    order,splits,generate = bench.protocol(block)
    if (tuple(bench.FAMILIES)!=families or tuple(order)!=modes or tuple(splits)!=families
            or any(splits[s][1]!=n or len(generate(s))!=n for s in families)):
        raise ValueError(f'Changed V124 roster or ordering for {block}')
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
    if mode not in (*CONTROLS,'v120'):
        raise ValueError('Unknown policy')
    return 'fixed' if mode=='fixed' else 'full'


def intervention(case):
    return old.intervention(dict(case,v46=case['v120']))


def _paired(fn,cases):
    result = fn([dict(c,v46=c['v120']) for c in cases])
    return {key:{k.replace('v46','v120'):v for k,v in row.items()} for key,row in result.items()}


def interventions(cases):
    return _paired(old.interventions,cases)


def paired_generation(cases):
    return _paired(old.paired_generation,cases)


def compare_live(study,mode,cases):
    """V120 and nospin use V119. All other modes use V123."""
    if mode in ('v120','nospin'):
        def reference(w):
            u = w['steps'][0]
            first = dict(radius_deg=u['radius_reference_deg'],tail_prob=u['tail_reference_prob'])
            return dict(w,steps=[first])
        cases = [dict(c,windows=[reference(w) for w in c['windows']]) for c in cases]
    return old.compare_live(study,mode,cases)


def fee(record,actor=True):
    p = record['breach']
    cost = (32.*(p-.10)+.5*max(0.,record['peak_mm']-14.)-7.*record['return_value']
            -6.*record['advantage']*actor)
    return .001*max(-16.,min(16.,cost))


def _field(record,mode):
    p,peak,r,adv = (record[k] for k in ('breach','peak_mm','return_value','advantage'))
    if not (0.<=p<=1. and 0.<=peak<float('inf') and isfinite(r) and -1.<=adv<=1.):
        raise ValueError('Invalid early forecast')
    if mode=='nopair' and adv:
        raise ValueError('Pair term in the regression control')
    expected = 0. if mode=='noearly' else fee(record)
    if not isclose(record['fee_m'],expected,abs_tol=1.e-9,rel_tol=0.):
        raise ValueError('Incorrect early fee')
    alarm = mode!='noearly' and (p>=.20 or peak>=17.)
    if record['alarm'] is not alarm:
        raise ValueError('Incorrect alarm')


def active(mode,k):
    return mode!='v120' and k in (1,2)


def without(s,*,actor_only=False):
    """Remove the fee or just its paired actor within the actual feasible set. Do not rerun planning."""
    candidates = [i for i,f in enumerate(s['review']) if f['feasible']]
    def prior(i):
        q = s['review'][i]
        a = q['early124']
        return q['costs']['full']-a['fee_m']+(fee(a,False) if actor_only else 0.)
    i = min(candidates,key=prior)
    a,b = s['review'][i],s['review'][s['selected_index']]
    different = (a['body'],a['first'])!=(b['body'],b['first'])
    return dict(index=i,command=different,queue=i!=s['selected_index'])


def attribution(s,mode):
    return dict(without=without(s),faster=s['requested_hz']!=legacy_hz(s),
                regression=without(s,actor_only=True) if mode!='noearly' else None)


def legacy_hz(s):
    if not s['queue_length']:
        return s['requested_hz']
    a = s['angular']
    chosen = s['review'][s['selected_index']]
    fast = (a['radius_deg']>=24. or a['tail_prob']>=.15 or s['raw_first_peak_mm']>=14.
            or s['body'] or s['reserve']['active'] or s.get('rescue') or chosen['finish120']['tip']>=.15)
    return 30. if fast else 15.


def validate_record(s,mode):
    key = legacy(mode)
    logged = 'full' if mode in ('v120','noearly') else mode
    if s['vector']['mode']!=logged:
        raise ValueError('Wrong V124 screening policy')
    enabled = active(mode,s['stroke'])
    pools = [s['review']]
    if s.get('rescue'):
        pools.append(s['rescue']['primary']['review'])
    for pool in pools:
        for f in pool:
            if ('early124' in f)!=enabled:
                raise ValueError('Missing or spurious early contact estimate')
            if enabled:
                _field(f['early124'],mode)
    base = legacy_hz(s)
    hz = base
    if s['queue_length'] and enabled:
        a = s['review'][s['selected_index']]['early124']
        if a['alarm']:
            hz = 30.
        if s.get('guard124')!=attribution(s,mode):
            raise ValueError('Incorrect early intervention summary')
    elif 'guard124' in s:
        raise ValueError('Claimed an unexecuted intervention')
    if s['requested_hz']!=hz:
        raise ValueError('Incorrect safety feedback rate')
    # Reuse V120 control checks without overloading the older noearly switch.
    prior.validate_record(dict(s,vector=dict(s['vector'],mode=key),requested_hz=base),key)


def screening(rows,mode):
    """Validate the V124 extension before rechecking V112 screening and retries."""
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
            alarm = 'guard124' in s and s['review'][s['selected_index']]['early124']['alarm']
            for f in frames:
                if alarm!=('brake_mm' in f):
                    raise ValueError('Alarm frames and feedback attribution disagree')
                if alarm and (not 0.<=f['brake_mm']<=20.00001 or (f['lift'] and f['brake_mm'])):
                    raise ValueError('Invalid earlier brake offset')
    return old.screening([dict(r,searches=[convert(s) for s in r['searches']]) for r in rows],key)


def effects(rows):
    """Count forecasts once per issued action. First crossings and successes count layouts."""
    selected = [(r,s) for r in rows for s in r['searches'] if 'guard124' in s]
    def part(group):
        items = []
        for r,s in group:
            k = s['stroke']
            if s['issued']!=r['actions'][k]:
                raise ValueError('Issued early contact differs from execution')
            a = s['review'][s['selected_index']]['early124']
            actual = r['strokes'][k]['peak_mm']
            items.append((a,actual))
        alarm = [(a,x) for a,x in items if a['alarm']]
        frames = [[f['brake_mm'] for f in r['servo'] if f['stroke']==s['stroke'] and 'brake_mm' in f]
                  for r,s in group]
        changed = [(r,s) for r,s in group if s['guard124']['without']['command']]
        return dict(issued=len(group),alarms=len(alarm),alarm_breaches=sum(x>20. for _,x in alarm),
                    faster=sum(s['guard124']['faster'] for _,s in group),
                    brake_frames=sum(sum(x>0. for x in step) for step in frames),
                    brake_pushes=sum(any(step) for step in frames),
                    max_brake_mm=max((x for step in frames for x in step),default=0.),
                    breaches=sum(x>20. for _,x in items),
                    mean_forecast=mean(a['breach'] for a,_ in items) if items else None,
                    brier=mean((a['breach']-(x>20.))**2 for a,x in items) if items else None,
                    peak_mae_mm=mean(abs(a['peak_mm']-x) for a,x in items) if items else None,
                    changed=len(changed),actor_changed=sum(bool(s['guard124']['regression'] and
                        s['guard124']['regression']['command']) for _,s in group),
                    different_queue=sum(s['guard124']['without']['queue'] for _,s in group),
                    changed_passes=sum(r['success'] for r,_ in changed))
    switched = [r for r in rows if any(s.get('guard124',{}).get('without',{}).get('command',False)
                                        for s in r['searches'])]
    first = [r['crossing']['push'] for r in rows if r['crossing']]
    return dict(**part(selected),by_push={str(k+1):part([(r,s) for r,s in selected if s['stroke']==k])
                                           for k in (1,2)},
                switched_layouts=len(switched),switched_passes=sum(r['success'] for r in switched),
                first_by_push={str(k):first.count(k) for k in range(1,6)},
                early_breaches=sum(k<=3 for k in first))


def early_crossing(row):
    event = row['crossing']
    return bool(event and event['push']<=3)


def exposure(cases,a,b):
    """Use all starts, even when one controller stopped before the third action."""
    clear = lambda mode: [not early_crossing(c[mode]) for c in cases]
    counts,p = discordant(clear(a),clear(b))
    return dict(only_baseline=counts['gained'],only_challenger=counts['lost'],
                both=counts['neither'],neither=counts['both'],exact_mcnemar_p=p,
                reduction=(counts['gained']-counts['lost'])/len(cases))
