"""V128 study design and standard-library checks shared with the portable recount."""
from collections import Counter
from math import isclose, isfinite

from continual_lab.score_report import p95
from guard_lab.score_protocol import (FAMILIES, PHASES, TEST, reference_uncertainty,
                                      rotation_targets, stability, targets, uncertainty)

BASELINE = ('v124', 'full')
CONTROLS = ('nosweep', 'novision', 'notip', 'nolearn', 'nospin', 'full')
DESIGN = {'gate': (FAMILIES, 3, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}


def verify_schedule(bench, block):
    families, count, modes = DESIGN[block]
    order, spec, generate = bench.protocol(block)
    if (tuple(bench.FAMILIES) != families or tuple(order) != modes or tuple(spec) != families
            or any(spec[s][1] != count or len(generate(s)) != count for s in families)):
        raise ValueError(f'Unexpected V128 {block} schedule')
    return families, modes, generate


def verify_cases(study, block):
    families, count, modes = DESIGN[block]
    ids = [(block, s, i) for s in families for i in range(count)]
    rows = study['cases']
    if (study['layouts'] != len(ids)
            or [(r['block'], r['split'], r['case']) for r in rows] != ids
            or any(set(r) != {'block', 'split', 'case', *modes} for r in rows)):
        raise ValueError(f'Missing, reordered or extra V128 {block} layout')


def compare_live(study, mode, cases):
    """Check forecasts on the final issued command, including a changed selection."""
    baseline = mode in ('v124', 'nospin')
    names = {'radius_deg': 'radius_reference_deg', 'tail_prob': 'tail_reference_prob'}
    count = 0
    for c, record in zip(study['cases'], cases, strict=True):
        if (c['split'], c['case']) != (record['split'], record['case']):
            raise ValueError('Wrong forecast identity')
        issued = [s for s in c[mode]['searches'] if s['queue_length']]
        for s, window in zip(issued, record['windows'], strict=True):
            step, live = window['steps'][0], s['angular']
            if s['stroke'] + 1 != window['push'] or any(
                    not isclose(live[k], step[v if baseline else k], abs_tol=1.e-6, rel_tol=0.)
                    for k, v in names.items()):
                raise ValueError('Logged angular estimate differs from the issued-action forecast')
            count += 1
    return count


def committed(row):
    """A checked alternative that was abandoned never enters the forecast denominators."""
    return [s for s in row['searches'] if s['queue_length']]


def validate_trial(row, mode):
    n = len(row['strokes'])
    executed = committed(row)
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
    checks = [(s['stroke'], f['tick'], f['index'], f['retreat'])
              for s in row['searches'] for f in (s.get('descent128') or {}).get('checks', [])]
    if checks != [(f['stroke'], f['tick'], f['index'], f['retreat']) for f in row['preflight']]:
        raise ValueError('Inconsistent preflight camera log')


def alternatives(s):
    """Withdraw one proposal cost (plus its veto) with the remaining candidates fixed."""
    d = s.get('descent128')
    if not d:
        return {}

    def best(term):
        def allowed(r):
            return ((term == 'edge_m' or not r['sweep_block'])
                    and (term == 'tip_m' or not r['tip_block']))
        valid = [i for i, r in enumerate(d['rows']) if r and allowed(r)]
        def price(i):
            r = d['rows'][i]
            return r['total_m'] - (s['review'][i]['learn_m'] if term == 'learn_m' else r[term])
        return min(valid, key=price, default=None)

    return {mode: best(term) for mode, term in (('nosweep', 'edge_m'), ('notip', 'tip_m'),
                                                ('nolearn', 'learn_m'), ('nospin', 'angular_m'))}


def check_price(q, r, mode):
    gap = min(r['gap_mm'])
    p15, p45 = [max(t[j] for t in r['tilt_prob']) for j in (1, 2)]
    if (not 0. <= r['prob'] <= 1. or not 0. <= r['radius'] <= 180.
            or not 0. <= r['spread_deg'] < float('inf') or abs(q['learn_m']) > .004000001
            or (mode == 'nolearn' and q['learn_m'] != 0.)
            or len(r['mass']) != 3 or not isclose(sum(r['mass']), 1., abs_tol=1.e-6)
            or any(not 0. <= p <= 1. for p in r['mass'])):
        raise ValueError('Invalid forecast or bounded policy fee')
    edge = 0. if mode == 'nosweep' else .00060*max(0., 4.-gap)
    tip = 0. if mode == 'notip' else min(.018, .009*p15+.020*p45)
    angular = 0. if mode == 'nospin' else .002*r['prob']+.00002*min(30., r['spread_deg'])
    expected = dict(p15=p15, p45=p45, edge_m=edge, tip_m=tip, angular_m=angular,
                    fee_m=edge+tip+angular, total_m=q['prior_m']+q['learn_m']+edge+tip+angular)
    geometry = mode != 'nosweep' and gap < 1.2
    tipping = mode != 'notip' and p45 >= .35
    if (r['total_m'] != q['cost_m'] or r['sweep_block'] is not geometry or r['tip_block'] is not tipping
            or r['blocked'] is not (geometry or tipping)
            or any(not isclose(r[k], v, abs_tol=1.e-9, rel_tol=0.) for k, v in expected.items())):
        raise ValueError('Incorrect descent risk charge or rejection')


def validate_selection(s, mode):
    chosen = s['selected_index']
    if bool(s['queue_length']) != (chosen is not None):
        raise ValueError('Unissued selection')
    enabled = mode != 'v124' and s['allowed'] > 0
    record = s.get('descent128')
    if bool(record) != enabled:
        raise ValueError('Unexpected V128 review')
    if not enabled:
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
    if s['alternatives'] != alternatives(s):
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
    if (len(checks) > 2 or bool(checks) != (mode != 'novision' and current is not None)):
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


def descent(rows):
    """Distinguish candidate, attempted-action, camera and layout counts."""
    searches = [s for r in rows for s in r['searches'] if s.get('descent128')]
    reviews = [s['descent128'] for s in searches]
    candidates = [v for a in reviews for v in a['rows'] if v is not None]
    checks = [f for r in rows for f in r['preflight']]
    strokes = [s for r in rows for s in r['strokes']]
    attempts = strokes+[r['abort'] for r in rows if r['abort']]
    phases = Counter(r['crossing']['phase'] for r in rows if r['crossing'])
    return dict(reviews=len(reviews), candidates=len(candidates),
                blocked=sum(v['blocked'] for v in candidates),
                vetoes=sum(a['proposed'] is None for a in reviews),
                reranked=sum(a['proposed'] is not None and a['proposed'] != a['prior'] for a in reviews),
                changes=sum(a['selected'] is not None and a['selected'] != a['prior'] for a in reviews),
                proposal_changes={mode: sum(s['alternatives'][mode] != s['descent128']['proposed']
                                            for s in searches)
                                  for mode in ('nosweep', 'notip', 'nolearn', 'nospin')},
                preflight=len(checks), all_visible=sum(f['valid_poses'] == 3 for f in checks),
                retreats=sum(f['retreat'] for f in checks),
                early_hand=sum(f['hand_first_tick'] is not None and f['hand_first_tick'] <= f['tick']
                               for f in checks),
                max_fk_error_mm=max((f['fk_error_mm'] for f in checks), default=None),
                positive_rise=sum(f['retreat'] and f['rise_mm'] > 0. for f in checks),
                replanned=sum(bool(a['checks']) and a['selected'] is not None
                              and any(f['retreat'] for f in a['checks']) for a in reviews),
                aborted=sum(bool(r['abort_ticks']) for r in rows),
                abort_ticks=sum(r['abort_ticks'] for r in rows),
                descent_contacts=sum(s['descent_contact_tick'] is not None for s in attempts),
                postprobe_contacts=sum(s['descent_contact_tick'] is not None and s['start'] > 0 for s in attempts),
                sweep_veto=sum(v['sweep_block'] for v in candidates),
                tip_veto=sum(v['tip_block'] for v in candidates),
                stale=sum(f['stale'] for a in reviews for f in a['checks']),
                tilted=sum(r['tip']['first'] is not None for r in rows),
                crossings={p: phases[p] for p in PHASES},
                hover_ms_p95=p95([f['ms'] for f in checks]) if checks else None)


def counts(rows):
    return dict(trials=len(rows), decisions=sum(len(r['planning_ms']) for r in rows),
                strokes=sum(len(r['strokes']) for r in rows),
                physics_ticks=sum(r['physics_ticks'] for r in rows),
                servo_updates=sum(len(r['servo']) for r in rows),
                preflight_updates=sum(len(r['preflight']) for r in rows))


def aggregate(rows):
    """Recount headline metrics identically inside the standard-library archive."""
    from statistics import mean
    calls = [t for r in rows for t in r['planning_ms']]
    under = sum(t < 80. for t in calls)
    clock = dict(decisions=len(calls), mean_ms=mean(calls), max_ms=max(calls), p95_ms=p95(calls),
                 under_80_ms=under, at_least_80_ms=len(calls)-under, p95_under_80_ms=p95(calls) < 80.)
    hits = sum(r['final_mm'] <= 10. for r in rows)
    wins = sum(r['success'] for r in rows)
    breaches = sum(r['peak_mm'] > 20. for r in rows)
    return dict(**counts(rows), successes=wins, within_10_mm=hits, breaches=breaches,
                outcomes=dict(Counter(r['status'] for r in rows)),
                failure=dict(drift_only=hits-wins, goal_only=len(rows)-breaches-wins, both=breaches-hits+wins),
                mean_final_mm=mean(r['final_mm'] for r in rows),
                mean_peak_mm=mean(r['peak_mm'] for r in rows),
                mean_abs_transverse_mm=mean(r['abs_transverse_mm'] for r in rows),
                mean_abs_longitudinal_mm=mean(r['abs_longitudinal_mm'] for r in rows),
                servo=dict(frames=sum(len(r['servo']) for r in rows)),
                descent=descent(rows), all_calls=clock)
