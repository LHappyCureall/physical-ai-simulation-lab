"""V140 portable decision checks, including actual steering, time and whole-trajectory drift.

The inherited V128 selection validator assumes exactly two vetoes. Preserve its
approach and exposure invariants here while checking the third veto, the V138
fee and fixed-candidate sensitivity on the actual V140 records.
"""
from math import isclose, isfinite

from descent_lab import score_protocol as prior
from focus_lab.score_protocol import fine_length, without_update
from pivot_lab.score_protocol import offered


STAGES = ('approach', 'push', 'lift', 'settle')
EXTRA = ('phase', 'risk_m', 'risk_block', 'rl', 'rl_m')


def pick(rows, remove):
    """Compare proposals at the current state. Preserve all unrelated vetoes."""
    valid = (i for i, r in enumerate(rows) if r and not r['sweep_block'] and not r['tip_block']
             and (remove == 'risk' or not r.get('risk_block', False)))
    return min(valid, key=lambda i: rows[i]['total_m']-rows[i].get(remove+'_m', 0.), default=None)


def alternatives(search):
    d = search.get('descent128')
    if not d:
        return {}
    # Retain every phase veto when withdrawing one of the four inherited charges.
    rows = [None if row and row.get('risk_block') else row for row in d['rows']]
    return prior.alternatives(dict(search, descent128=dict(d, rows=rows)))


def decisions(search):
    rows = (search.get('descent128') or {}).get('rows', [])
    search.update(alternatives=alternatives(search),
                  without_risk=pick(rows, 'risk'), without_rl=pick(rows, 'rl'))
    return search


def check_price(q, r, mode):
    if mode == 'v136':
        if any(k in r for k in EXTRA):
            raise ValueError('New policy data on V136')
        return prior.check_price(q, r, 'full')

    if not all(k in r for k in EXTRA):
        raise ValueError('Missing phase decision')
    p, rl = r['phase'], r['rl']
    drift = [p[s+'_mm'] for s in STAGES] + [p['peak_mm']]
    xy = p['xy_mm']
    if (any(not 0. <= d < float('inf') for d in drift) or max(drift[:-1]) != drift[-1]
            or not 0. <= p['spread_mm'] < float('inf')
            or not 0. <= p['breach'] <= 1. or not 0. <= p['breach_raw'] <= 1.
            or len(xy) != 5 or any(len(frame) != 3 for frame in xy)
            or any(len(point) != 2 or not all(map(isfinite, point)) for frame in xy for point in frame)
            or not -1. <= rl['gain'] <= 1. or not 0. <= rl['dual'] <= 2.5 or not 0. <= rl['prob'] <= 1.):
        raise ValueError('Invalid phase forecast or policy prediction')
    risk = 0. if mode == 'norisk' else min(.020, .018*p['breach']+.0005*max(0., p['peak_mm']-15.))
    update = 0. if mode == 'norl' else max(-.006, min(.010, -.010*(rl['gain']-rl['dual']*rl['prob'])))
    stop = mode != 'norisk' and p['breach'] >= .70
    original = r['sweep_block'] or r['tip_block']
    if (r['risk_block'] is not stop or r['blocked'] is not (original or stop)
            or not isclose(r['risk_m'], risk, abs_tol=1.e-9, rel_tol=0.)
            or not isclose(r['rl_m'], update, abs_tol=1.e-9, rel_tol=0.)):
        raise ValueError('Incorrect phase charge, rejection or return fee')
    # Validate the unchanged geometry, tilt, angular and older V130 charges
    # against the recorded total. Account for the two new fees exactly once.
    prior.check_price(dict(q, prior_m=q['prior_m']+risk+update),
                      dict(r, fee_m=r['fee_m']-risk-update, blocked=original), 'full')


def validate_selection(s, mode):
    chosen = s['selected_index']
    if bool(s['queue_length']) != (chosen is not None):
        raise ValueError('Unissued selection')
    enabled = s['allowed'] > 0
    record = s.get('descent128')
    if bool(record) != enabled:
        raise ValueError('Unexpected V128 review')
    if not enabled:
        if s['alternatives'] or s['without_risk'] is not None or s['without_rl'] is not None:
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
        check_price(q, r, mode)
    if (s['alternatives'] != alternatives(s)
            or any(s['without_'+term] != pick(rows, term) for term in ('risk', 'rl'))):
        raise ValueError('Inconsistent retrospective proposal')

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


def validate_phases(stroke):
    """Independently assign an early or late crossing from absolute tick indices."""
    peak = stroke['phase_actual']
    start, end, raised = stroke['phase_ticks']
    if not (stroke['start'] < start < end < raised < stroke['end']):
        raise ValueError('Invalid phase boundaries')
    tick = stroke['first_breach_tick']
    event = None
    if tick is not None:
        if tick <= start:
            event = 'approach'
        elif tick <= start+(2*(end-start)+2)//3:
            event = 'early_push'
        elif tick <= end:
            event = 'late_push'
        elif tick <= raised:
            event = 'lift'
        else:
            event = 'settle'
    if (set(peak) != set(STAGES) or any(not 0. <= v < float('inf') for v in peak.values())
            or not isclose(max(peak.values()), stroke['peak_mm'], rel_tol=0., abs_tol=1.e-8)
            or stroke['phase_event'] != event
            or len(stroke['centers_mm']) != 5 or any(len(frame) != 3 for frame in stroke['centers_mm'])
            or any(len(pt) != 2 or not all(map(isfinite, pt)) for frame in stroke['centers_mm'] for pt in frame)):
        raise ValueError('Inconsistent peak drift, first crossing or XY trajectory')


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
        validate_selection(s, mode)
    for stroke in row['strokes']:
        validate_phases(stroke)
    checks = [(s['stroke'], f['tick'], f['index'], f['retreat'])
              for s in row['searches'] for f in (s.get('descent128') or {}).get('checks', [])]
    if checks != [(f['stroke'], f['tick'], f['index'], f['retreat']) for f in row['preflight']]:
        raise ValueError('Inconsistent preflight camera log')


def validate_trial(row, mode):
    """All six controllers retain the V130 fee, burst, second camera and V134 actor."""
    if mode not in ('v136', 'norisk', 'norl', 'nospin', 'nodepth', 'full'):
        raise ValueError('Unknown phase controller')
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
