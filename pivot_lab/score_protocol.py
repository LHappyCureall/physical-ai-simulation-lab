"""Portable V136 study protocol and accounting for actual third-push choices."""
from collections import Counter
from math import hypot, isclose, isfinite

from descent_lab import score_protocol as prior
from focus_lab import score_protocol as focus132
from focus_lab.score_protocol import (
    FAMILIES, PHASES, TEST, aggregate, counts, fine_effect, fine_length, focus,
    reference_uncertainty, rotation_targets, stability, stats, targets, uncertainty)

BASELINE = ('v132', 'full')
CONTROLS = ('noactor', 'noservo', 'nospin', 'nobudget', 'full')
DESIGN = {'gate': (FAMILIES, 3, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}


def verify_schedule(bench, block):
    families, count, modes = DESIGN['paired' if block == 'smoke' else block]
    order, spec, generate = bench.protocol(block)
    if (tuple(bench.FAMILIES) != families or tuple(order) != modes or tuple(spec) != families
            or any(spec[s][1] != count or len(generate(s)) != count for s in families)):
        raise ValueError(f'Unexpected V136 {block} schedule')
    return families, modes, generate


def verify_cases(study, block):
    families, n, modes = DESIGN[block]
    expected = [(block, s, i) for s in families for i in range(n)]
    if (study['layouts'] != len(expected)
            or [(c['block'], c['split'], c['case']) for c in study['cases']] != expected
            or any(set(c) != {'block', 'split', 'case', *modes} for c in study['cases'])):
        raise ValueError(f'Missing, reordered or extra V136 {block} layout')


def compare_live(study, mode, cases):
    """V132 and nospin use the V131 model. Check each executed V135 or V131 forecast."""
    key = 'v124' if mode in ('v132', 'nospin') else 'full'
    rows = [dict(split=c['split'], case=c['case'], **{key:c[mode]}) for c in study['cases']]
    return prior.compare_live(dict(cases=rows), key, cases)


def command_key(command):
    if len(command) != 5 or not all(map(isfinite, command)) or command[4] <= 0.:
        raise ValueError('Invalid generated contact command')
    return tuple(command)


def generated(actor):
    """Rebuild each ±4 mm endpoint from the parent and its local left axis."""
    n = len(actor['commands'])
    indicators = [n, actor['screened'], actor['shifts'], actor['eligible']]
    if (n > 3 or any(type(v) is not int for v in indicators) or sorted(indicators) != indicators
            or len(set(actor['indices'])) != n or any(type(i) is not int or i < 0 for i in actor['indices'])):
        raise ValueError('Invalid V134 proposal counts')
    proposals = []
    for cmd, base, shift, prob, d, _ in zip(*(actor[k] for k in (
            'commands', 'parents', 'left_mm', 'probabilities', 'distances', 'indices')), strict=True):
        command_key(base)
        u, v = base[2]-base[0], base[3]-base[1]
        scale = hypot(u, v)
        if (scale < .001 or abs(shift) != 4. or len(prob) != 3
                or not all(0. <= p <= 1. for p in prob)
                or not isclose(sum(prob), 1., abs_tol=1.e-8)
                or prob[1 if shift < 0. else 2] != max(prob[1:]) or abs(prob[1]-prob[2]) < .03
                or not 0. <= d < float('inf')):
            raise ValueError('Invalid actor prediction')
        expected = (base[2]-.001*shift*v/scale, base[3]+.001*shift*u/scale)
        if (cmd[:2] != base[:2] or cmd[4:] != base[4:]
                or any(abs(a-b)>1.e-9 for a,b in zip(cmd[2:4], expected, strict=True))):
            raise ValueError('Actor command differs from the lateral proposal')
        proposals.append(command_key(cmd))
    if len(set(proposals)) != len(proposals):
        raise ValueError('Duplicate actor proposal')
    return proposals


def offered(search):
    """Trace new commands through verification and any later withdrawal."""
    actor = search['actor134']
    moves = generated(actor) if actor else []
    if not moves:
        return []
    reserve = search['rejected_primary']
    pool = search['review'] if reserve is None else reserve
    d = search['descent128'] if reserve is None else None
    if reserve and any(q['feasible'] for q in reserve):
        raise ValueError('Feasible trajectory in rejected primary search')
    out = []
    # A first contact may head multiple multi-stroke queues. Count it once per stage.
    for cmd in moves:
        ids = [i for i, q in enumerate(pool) if q['body'] == 0 and command_key(q['first']) == cmd]
        ok = [i for i in ids if pool[i]['feasible']]
        safe = [i for i in ok if d and not d['rows'][i]['blocked']]
        proposed = bool(d and d['proposed'] in safe)
        issued = bool(d and d['selected'] in safe and tuple(search['issued']) == cmd)
        out.append(dict(verified=bool(ids), feasible=bool(ok), safe=bool(safe),
                        proposed=proposed, issued=issued))
    return out


def validate_trial(row, mode):
    """All V136 arms retain the V132 cameras, safety checks and bounded V130 fee."""
    if mode not in (*BASELINE, *CONTROLS):
        raise ValueError('Unknown controller')
    focus132.validate_trial(row, 'full')
    if any(not (0. < ms < float('inf')) for ms in row['planning_ms']):
        raise ValueError('Invalid planning time')
    for s in row['searches']:
        a = s['actor134']
        if (a is None) != (mode == 'v132'):
            raise ValueError('Unexpected actor trace')
        if a is not None:
            if a['disabled'] is not (mode == 'noactor'):
                raise ValueError('Actor ablation differs from requested mode')
            if a['eligible'] and (s['stroke'] != 2 or a['disabled']):
                raise ValueError('Actor ran outside third decision')
        if not 1 <= s['depth'] <= 5-s['stroke'] or any(q['depth'] > s['depth'] for q in s['review']):
            raise ValueError('Invalid horizon depth')
        if offered(s) != s['offers134']:
            raise ValueError('Incorrect third-push contact accounting')
    for f in row['servo']:
        if fine_length(f) > 1.e-6:
            k = f['stroke']
            s = next(q for q in row['searches'] if q['stroke'] == k)
            if (mode in ('v132', 'noservo') or k < 2 or s['body'] != 0 or f['lift']
                    or f['valid_poses'] != 3 or abs(f['fine_along_mm']) > 1.e-6
                    or abs(f['fine_left_mm']) > 1.250001):
                raise ValueError('Unexpected adaptive trajectory correction')


def failure(row):
    """Label the terminal XY miss only after ruling out all-tick drift failure."""
    x, y = row['longitudinal_mm'], row['transverse_mm']
    if not isclose(hypot(x,y), row['final_mm'], abs_tol=1.e-6, rel_tol=0.):
        raise ValueError('Terminal axes disagree with target distance')
    if row['peak_mm'] > 20.:
        return 'drift'
    if row['final_mm'] <= 10.:
        return 'pass'
    if abs(y) > abs(x):
        return 'lateral'
    return 'short' if x < 0 else 'long'


def third(row):
    return next((s for s in row['searches'] if s['stroke'] == 2), None)


def first_change(a, b, limit=1.):
    """Nominal XY shift over a common push index, duration and execution excluded."""
    for j, (x, y) in enumerate(zip(a['actions'], b['actions']), 1):
        if max(1000.*hypot(x[i]-y[i], x[i+1]-y[i+1]) for i in (0, 2)) > limit:
            return j
    return None


def stage(rows, k):
    done = [r for r in rows if len(r['strokes']) > k]
    samples = [f for r in done for f in r['servo'] if f['stroke'] == k]
    return dict(executed=len(done),
                target_mm=stats(r['strokes'][k]['miss_mm'] for r in done),
                abs_lateral_mm=stats(abs(r['strokes'][k]['transverse_mm']) for r in done),
                breaches=sum(r['strokes'][k]['cumulative_peak_mm'] > 20. for r in done),
                changes=sum(fine_length(f) > 1.e-6 for f in samples),
                lateral_changes=sum(abs(f['fine_left_mm']) > 1.e-6 for f in samples))


def policy(rows):
    searches = [s for r in rows if (s := third(r))]
    offers = [f for s in searches for f in s['offers134']]
    issued = [r for r in rows if (s := third(r)) and any(f['issued'] for f in s['offers134'])]
    seconds = [s for r in rows for s in r['searches'] if s['stroke'] == 1]
    counts = {k:sum(f[k] for f in offers) for k in ('verified','feasible','safe','proposed','issued')}
    if counts['issued'] != len(issued):
        raise ValueError('Repeated actor credit on a single push')
    return dict(failure=dict(Counter(map(failure, rows))),
                second_depth=dict(Counter(str(s['depth']) for s in seconds)),
                third_calls=sum(len(r['planning_ms']) > 2 for r in rows), third_searches=len(searches),
                actor_queries=sum(bool(s['offers134']) for s in searches),
                commands=len(offers), **counts, issued_passes=sum(r['success'] for r in issued),
                issued_breaches=sum(r['peak_mm'] > 20. for r in issued),
                stages=[stage(rows, k) for k in range(5)])


def pivot(cases, modes):
    for c in cases:
        reference = c[modes[0]]['probe']
        for m in modes[1:]:
            if any(c[m]['probe'][k] != reference[k] for k in ('error_mm', 'angle_deg', 'correction_mm')):
                raise ValueError('The paired arms used different post-probe fusion results')
    by_mode = {m:policy([r[m] for r in cases]) for m in modes}
    pairs = []
    if set(modes) == set(BASELINE):
        for c in cases:
            a, b = [c[m] for m in BASELINE]
            first = first_change(a, b)
            result = ('both' if a['success'] and b['success'] else
                      'lost' if a['success'] else 'gained' if b['success'] else 'neither')
            pairs.append(dict(split=c['split'], case=c['case'], pair=result, first_over_1mm=first,
                              same_length=len(a['actions']) == len(b['actions']),
                              v132=failure(a), full=failure(b)))
    return dict(by_mode=by_mode, pairs=pairs)
