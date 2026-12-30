"""Portable V144 decision checks, including temporal causality of brake and recovery."""
from math import dist, isclose, isfinite

from descent_lab import score_protocol as prior
from focus_lab.score_protocol import fine_length, without_update
from phase_lab import score_checks as phase
from phase_lab.score_checks import alternatives, validate_phases
from pivot_lab.score_protocol import offered


def price(rl):
    if (not -1. <= rl['gain'] <= 1. or not 0. <= rl['prob'] <= 1.
            or not 0. <= rl['dual'] <= 2.5):
        raise ValueError('Invalid return, cost or multiplier')
    return max(-.006, min(.010, -.010*(rl['gain']-rl['dual']*rl['prob'])))


def pick(rows, remove):
    """Restore V138 under the return ablation. Preserve unrelated fees and vetoes."""
    if remove == 'risk':
        return phase.pick(rows, remove)
    def cost(i):
        row = rows[i]
        if remove == 'recover':
            return row['total_m'] - row.get('recover_m', 0.)
        rl = row['rl']
        increment = row['rl_m'] - price(rl.get('prior', rl))
        return row['total_m'] - increment
    return min((i for i,r in enumerate(rows) if r and not r['blocked']), key=cost, default=None)


def decisions(search):
    rows = (search.get('descent128') or {}).get('rows', [])
    search.update(alternatives=alternatives(search), without_risk=pick(rows, 'risk'),
                  without_rl=pick(rows, 'rl'), without_recovery=pick(rows, 'recover'))
    return search


def check_price(q, r, mode, recovery, k):
    rl = r['rl']
    if mode == 'v140':
        if 'recover_m' in r or 'prior' in rl:
            raise ValueError('New recovery or policy on V140')
        return phase.check_price(q, r, 'full')
    if 'prior' not in rl or 'recover_m' not in r:
        raise ValueError('Missing V143 cost')
    price(rl)
    price(rl['prior'])
    target = q['body'] == 0
    travel = dist(q['first'][:2], q['first'][2:4])
    fork = target and k == 1 and travel >= .030
    if (rl['dual'] != rl['prior']['dual'] or rl['target'] is not target
            or (rl['fork'] is not fork and abs(travel-.030) > 1.e-10)
            or not isfinite(rl['expected']) or not isfinite(rl['cvar'])
            or rl['cvar'] > rl['expected']+1.e-8 or not isfinite(rl['preference'])
            or not rl['fork'] and rl['preference'] != 0.
            or not target and any(rl[v] != rl['prior'][v] for v in ('gain','prob'))):
        raise ValueError('Invalid continuation utility')
    p = r['phase']
    recover = min(.018,.00085*max(0.,p['peak_mm']-12.)+.040*p['breach']) if recovery['active'] else 0.
    if not isclose(r['recover_m'],recover,abs_tol=1.e-9,rel_tol=0.):
        raise ValueError('Incorrect recovery charge')
    # Check the prior ranking on the untouched costs in validate_selection.
    # Only the fee decomposition here includes recovery alongside the base cost.
    chosen = rl['prior'] if mode == 'norl' else rl
    phase.check_price(dict(q,prior_m=q['prior_m']+recover),
                      dict(r,fee_m=r['fee_m']-recover,rl=chosen), 'full')


def requested_limit(peak, previous):
    """Independently rank all five admissible cuts in millimeters."""
    def objective(value):
        extra = max(0.,peak-.65*value-17.)
        return extra**2 + .055*value**2 + .018*(value-previous)**2
    return min((0.,3.,6.,8.,10.), key=objective)


def check_stroke(row, mode, k):
    """Replay velocity, observability, latch, available braking room and actual trim."""
    frames = [f for f in row['servo'] if f['stroke'] == k]
    events = row['events'][k]
    if not isinstance(events,list) or (mode == 'v140' and events):
        raise ValueError('Unexpected brake log')
    if mode != 'v140' and len(events) != len(frames):
        raise ValueError('Incomplete brake log')
    stroke = row['strokes'][k]
    end = int(240.*row['actions'][k][4])
    start = row['seen_start_mm'][k]
    if len(start) != 2 or any(not 0. <= x < float('inf') for x in start):
        raise ValueError('Malformed prior neighbor reading')
    previous = [(0, x, 0.) for x in start]
    held = 0.
    t0 = -1
    for j,f in enumerate(frames):
        t = f['local']
        if (type(t) is not int or t <= t0 or f['tick'] != stroke['push_start']+t
                or f['lift'] is not (t >= end)
                or not 0. <= f['physical_mm'] <= stroke['peak_mm']+1.e-8
                or abs(f['side_mm']) > 1.e-6 or not 0. <= f['correction_mm'] <= 10.000001):
            raise ValueError('Invalid brake tick or steering request')
        t0 = t
        if mode == 'v140':
            if abs(f['trim_mm']) > 1.e-6:
                raise ValueError('Unexpected trim on V140')
            continue
        e = events[j]
        if (type(e['alarm']) is not bool or type(e['latched']) is not bool
                or type(e['tick']) is not int or type(e['visible']) is not int
                or t != e['tick'] or f['neighbor_poses'] != e['visible']
                or len(f['radial_mm']) != 2
                or sum(x is not None for x in f['radial_mm']) != e['visible']):
            raise ValueError('Brake event differs from the exposure')
        # When one object disappears the other object must not supply its velocity.
        distances, velocities = [], []
        for i,x in enumerate(f['radial_mm']):
            old_t, old_d, v = previous[i]
            gap = t - old_t
            if x is None:
                x = old_d
                if gap > 24:
                    v = 0.
            else:
                if not 0. <= x < float('inf'):
                    raise ValueError('Bad radial observation')
                v = min(1.4,max(0.,(x-old_d)/gap)) if 0 < gap <= 32 else 0.
                previous[i] = (t,x,v)
            distances.append(x)
            velocities.append(v)
        d, peak = max(distances), e['forecast_mm']
        if not isclose(d,e['drift_mm'],abs_tol=1.e-6,rel_tol=0.) or not d-1.e-6 <= peak < float('inf'):
            raise ValueError('Invalid neighbor estimate')
        alarm = .40*end <= t < end and peak >= 19.25 and (max(velocities)*8. >= .8 or d >= 19.)
        if alarm and mode != 'nobrake':
            held = max(held,requested_limit(peak,held))
        along, side = f['prior_along_mm'], f['prior_side_mm']
        cap = max(0.,100.-side**2)**.5
        delta = max(0.,along+min(cap,held)) if held else 0.
        if (e['alarm'] is not alarm or e['latched'] is not bool(held)
                or not isclose(e['trim_mm'],delta,abs_tol=1.e-6,rel_tol=0.)
                or not isclose(f['trim_mm'],delta,abs_tol=1.e-6,rel_tol=0.)
                or not isclose(f['correction_mm'],dist((along-delta,side),(0.,0.)),
                               abs_tol=1.e-6,rel_tol=0.)):
            raise ValueError('Incorrect brake alarm, latch or executed trim')


def validate_events(row, mode):
    n = len(row['actions'])
    if (len(row['events']) != n or len(row['seen_start_mm']) != n or row['events'][0]
            or len(row['recovery']) != len(row['planning_ms'])
            or any(not 1 <= f['stroke'] < n for f in row['servo'])):
        raise ValueError('Missing brake or recovery history')
    for k in range(n):
        check_stroke(row, mode, k)
    for k, entry in enumerate(row['recovery']):
        if not k or mode == 'v140':
            if entry is not None:
                raise ValueError('Recovery at a probe or on V140')
            continue
        prior_events = row['events'][k-1]
        trigger = bool(prior_events and prior_events[-1]['latched'])
        active = trigger and mode != 'norecover'
        search = next((s for s in row['searches'] if s['stroke'] == k), None)
        review = search.get('descent128') if search else None
        changed = bool(review and review['proposed'] != search['without_recovery'])
        if (not isinstance(entry,dict) or entry['trigger'] is not trigger
                or entry['active'] is not active or entry['changed'] is not changed
                or changed and not active):
            raise ValueError('Incorrect one-step brake recovery')


def validate_selection(s, mode, recovery):
    chosen = s['selected_index']
    if bool(s['queue_length']) != (chosen is not None):
        raise ValueError('Unissued selection')
    enabled = s['allowed'] > 0
    record = s.get('descent128')
    if bool(record) != enabled:
        raise ValueError('Unexpected V128 review')
    if not enabled:
        if s['alternatives'] or any(s['without_'+k] is not None for k in ('risk','rl','recovery')):
            raise ValueError('Intervention without an approach review')
        return
    rows = record['rows']
    if (len(rows) != s['verified'] or sum(r is not None for r in rows) != s['allowed']
            or record['selected'] != chosen):
        raise ValueError('Misaligned approach inspection')
    for q, r in zip(s['review'], rows, strict=True):
        if q['feasible'] != (r is not None):
            raise ValueError('Inconsistent feasible set')
        if r is None:
            continue
        if (len(r['gap_mm']) != 3 or not all(map(isfinite, r['gap_mm']))
                or len(r['tilt']) != 3 or any(not 0. <= x <= 180. for x in r['tilt'])
                or len(r['tilt_prob']) != 3
                or any(len(p) != 3 or not 1. >= p[0] >= p[1] >= p[2] >= 0. for p in r['tilt_prob'])
                or not isfinite(r['fee_m']) or type(r['blocked']) is not bool):
            raise ValueError('Invalid clearance, fee or ordinal tilt prediction')
        check_price(q, r, mode, recovery, s['stroke'])
    if (s['alternatives'] != alternatives(s)
            or any(s['without_'+term] != pick(rows, term) for term in ('risk', 'rl'))):
        raise ValueError('Inconsistent retrospective proposal')

    if s['without_recovery'] != pick(rows, 'recover'):
        raise ValueError('Inconsistent recovery proposal')

    def eligible(i):
        return type(i) is int and 0 <= i < len(rows) and rows[i] is not None and not rows[i]['blocked']

    checks = record['checks']
    current = record['proposed']
    best = min((i for i in range(len(rows)) if eligible(i)),
               key=lambda i: rows[i]['total_m'], default=None)
    if current != best:
        raise ValueError('Wrong minimum-cost unblocked approach')
    prior = record['prior']
    feasible = [i for i, r in enumerate(rows) if r]
    if prior != min(feasible, key=lambda i: s['review'][i]['prior_m']):
        raise ValueError('Invalid prior ranking')
    if (len(checks) > 2 or bool(checks) != (current is not None)):
        raise ValueError('Wrong number of hover checks')
    for j, f in enumerate(checks):
        if current != f['index'] or not eligible(current) or type(f['retreat']) is not bool:
            raise ValueError('Invalid approach chain')
        limits = [2. if seen else 4. for seen in f['visible']]
        stale = any(v > 4. for v in f['shift_mm'])
        unsafe = any(gap < limit for gap, limit in zip(f['gap_mm'], limits, strict=True))
        if (len(limits) != 3 or f['limits_mm'] != limits or f['stale'] is not stale
                or f['retreat'] is not (unsafe or stale)):
            raise ValueError('Wrong visual clearance decision')
        offers = f['offers']
        if offers and (not f['retreat'] or stale or j > 0):
            raise ValueError('Unexpected replacement proposal')
        for offer in offers:
            i = offer['index']
            if (not eligible(i) or offer['cost_m'] != rows[i]['total_m']
                    or any(g < m+.5 for g, m in zip(offer['gap_mm'], limits, strict=True))
                    or sum((a-b)**2 for a, b in zip(s['review'][i]['first'][:2],
                           s['review'][current]['first'][:2], strict=True)) < .004**2 - 1.e-12):
                raise ValueError('Invalid back-up approach')
        if f['retreat']:
            current = f['next']
            if current != (min(offers, key=lambda x: x['cost_m'])['index'] if offers else None):
                raise ValueError('Missed the best visual replacement')
            if current is not None and (current == f['index'] or not eligible(current)
                                        or j+1 >= len(checks)):
                raise ValueError('Issued an unchecked replacement')
        elif j != len(checks)-1 or f['next'] != current:
            raise ValueError('Extra observation after acceptance')
    if current != chosen:
        raise ValueError('Executed a different command after preflight')


def validate_physics(row, mode):
    n = len(row['strokes'])
    executed = prior.committed(row)
    if (len(row['actions']) != n or not 1 <= n <= 5
            or [s['stroke'] for s in executed] != list(range(1, n))
            or len(row['planning_ms']) != n + (row['status'] == 'planner stop')):
        raise ValueError('Action, planning and search histories differ')
    stop = row['abort']
    if bool(stop) != bool(row['abort_ticks']) or (stop and row['status'] != 'planner stop'):
        raise ValueError('Unaccounted approach after the last executed action')
    intervals = row['strokes'] + ([stop] if stop else [])
    t, peak, hit = 0, 0., None
    for k, s in enumerate(intervals):
        if (s['start'] != t or s['end'] <= t or not 0. <= s['peak_mm'] < float('inf')
                or s['peak_mm'] < max(s['endpoint_mm']) or s['planning_ms'] != row['planning_ms'][k]):
            raise ValueError('Incomplete interval at a physical decision')
        peak = max(peak, s['peak_mm'])
        if peak != s['cumulative_peak_mm']:
            raise ValueError('Inconsistent peak over the attempted strokes')
        breach = s['first_breach_tick']
        if ((breach is None) != (s['peak_mm'] <= 20.)
                or (breach is not None and not (s['start'] <= breach <= s['end']))):
            raise ValueError('Invalid first crossing')
        if hit is None and breach is not None:
            hit = (k+1, breach, s['breach_phase'])
        t = s['end']
    crossing = row['crossing']
    observed = (crossing['push'], crossing['tick'], crossing['phase']) if crossing else None
    if (hit != observed or row['first_breach_tick'] != (hit[1] if hit else None)
            or row['physics_ticks'] != t or row['abort_ticks'] != t-row['strokes'][-1]['end']
            or row['peak_mm'] != peak or row['final_mm'] != intervals[-1]['miss_mm']
            or row['success'] is not (row['final_mm'] <= 10. and peak <= 20.)):
        raise ValueError('Incorrect all-tick result')
    for s in row['searches']:
        k = s['stroke']
        if (s['planning_ms'] != row['planning_ms'][k]
                or (s['queue_length'] and s['issued'] != row['actions'][k])):
            raise ValueError('Search did not issue the recorded command')
        validate_selection(s, mode, row['recovery'][s['stroke']])
    for stroke in row['strokes']:
        validate_phases(stroke)
    checks = [(s['stroke'], f['tick'], f['index'], f['retreat'])
              for s in row['searches'] for f in (s.get('descent128') or {}).get('checks', [])]
    if checks != [(f['stroke'], f['tick'], f['index'], f['retreat']) for f in row['preflight']]:
        raise ValueError('Inconsistent preflight camera log')


def validate_trial(row, mode):
    """All six controllers retain the V130 fee, burst, second camera and V134 actor."""
    if mode not in ('v140', 'nobrake', 'norl', 'nospin', 'norecover', 'full'):
        raise ValueError('Unknown phase controller')
    validate_events(row, mode)
    validate_physics(row, mode)
    for s in row['searches']:
        for q in s['review']:
            policy = q['update']
            active = q['feasible'] and s['stroke'] in (1, 2)
            if active != (policy is not None):
                raise ValueError('Policy update on the wrong candidate or push')
            if active:
                before, delta = policy['parent_fee_m'], policy['update_m']
                if (abs(before) > .004000001 or abs(delta) > .002000001
                        or not isclose(q['learn_m'], before+delta, abs_tol=1.e-9)):
                    raise ValueError('Incorrect V130 fee decomposition')
        if s['without_update'] != without_update(s):
            raise ValueError('V130 fixed-set price replay mismatch')
    for kind in ('preflight', 'servo'):
        last = None
        for f in row[kind]:
            a, b = f['primary'], f['valid_poses']
            acquire = (a < 3 and
                       (kind == 'preflight' or last is None or f['tick']-last >= 16))
            if (type(a) is not int or type(b) is not int or type(f['requested']) is not bool
                    or not 0 <= a <= b <= 3 or f['gained'] != b-a
                    or (f['gained'] and not f['requested'])
                    or any(len(f[k]) != f['gained'] for k in ('recovered', 'recovered_xyz_mm', 'recovered_deg'))
                    or len(set(f['recovered'])) != f['gained'] or not set(f['recovered']) <= {0, 1, 2}
                    or f['requested'] != acquire):
                raise ValueError('Inconsistent camera visibility or refresh')
            if acquire:
                last = f['tick']
    for f in row['servo']:
        length = fine_length(f)
        if not 0. <= length <= 20.000001:
            raise ValueError('Invalid change to inherited servo')
    probe = row['probe']
    if (len(probe['sha256']) != 64 or not set(probe['sha256']) <= set('0123456789abcdef')
            or probe['ticks'] != row['strokes'][0]['end']
            or probe['command'] != row['actions'][0]
            or not 0. <= probe['restore_max_abs'] <= 1.e-5):
        raise ValueError('Invalid restored probe or command')
    for key in ('top_error_mm', 'top_angle_deg', 'error_mm', 'angle_deg', 'correction_mm'):
        v = probe[key]
        if len(v) != 3 or any(x is not None and not 0. <= x < float('inf') for x in v):
            raise ValueError('Invalid measured probe error')
    if probe['extra'] != 2:
        raise ValueError('Unexpected consensus measurements')
    if any(not (0. < ms < float('inf')) for ms in row['planning_ms']):
        raise ValueError('Invalid planning time')
    for s in row['searches']:
        a = s['actor134']
        if a is None or a['disabled'] is not False or (a['eligible'] and s['stroke'] != 2):
            raise ValueError('Unexpected third-push proposal trace')
        if not 1 <= s['depth'] <= 5-s['stroke'] or any(q['depth'] > s['depth'] for q in s['review']):
            raise ValueError('Invalid horizon depth')
        if offered(s) != s['offers134']:
            raise ValueError('Incorrect third-push contact accounting')
    for f in row['servo']:
        if fine_length(f) > 1.e-6:
            k = f['stroke']
            s = next(q for q in row['searches'] if q['stroke'] == k)
            if (k < 2 or s['body'] != 0 or f['lift']
                    or f['valid_poses'] != 3 or abs(f['fine_along_mm']) > 1.e-6
                    or abs(f['fine_left_mm']) > 1.250001):
                raise ValueError('Unexpected adaptive trajectory correction')
