"""V132 roster, shared-probe bookkeeping and portable sensor statistics.

Only the standard library and the V128 portable checks are needed to
recount the saved score tables. Physical and RGB-D replay are separate.
"""
from math import hypot, isfinite, isclose
from statistics import mean, median

from continual_lab.score_report import p95
from descent_lab import score_protocol as prior
from descent_lab.score_protocol import (
    FAMILIES, PHASES, TEST, aggregate, counts, reference_uncertainty, rotation_targets,
    stability, targets, uncertainty)

BASELINE = ('v128', 'full')
CONTROLS = ('nosync', 'nofast', 'noview', 'noservo', 'notail', 'nolearn', 'full')
DESIGN = {'gate': (FAMILIES, 3, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}


def verify_schedule(bench, block):
    families, count, modes = DESIGN[block]
    order, spec, generate = bench.protocol(block)
    if (tuple(bench.FAMILIES) != families or tuple(order) != modes or tuple(spec) != families
            or any(spec[s][1] != count or len(generate(s)) != count for s in families)):
        raise ValueError(f'Unexpected V132 {block} schedule')
    return families, modes, generate


def verify_cases(study, block):
    families, n, modes = DESIGN[block]
    expected = [(block, s, i) for s in families for i in range(n)]
    if (study['layouts'] != len(expected)
            or [(c['block'], c['split'], c['case']) for c in study['cases']] != expected
            or any(set(c) != {'block', 'split', 'case', *modes} for c in study['cases'])):
        raise ValueError(f'Missing, reordered or extra V132 {block} layout')


def compare_live(study, mode, cases):
    """V128 and notail dispatch the V127 forecast. The others dispatch V131."""
    key = 'v124' if mode in ('v128', 'notail') else 'full'
    rows = [dict(split=c['split'], case=c['case'], **{key:c[mode]}) for c in study['cases']]
    return prior.compare_live(dict(cases=rows), key, cases)


def without_update(search):
    """Keep the V126 price and remove only the V130 increment."""
    contact = search.get('descent128')
    if not contact:
        return None
    def cost(i):
        update = search['review'][i]['update']
        return contact['rows'][i]['total_m'] - (update['update_m'] if update else 0.)
    return min((i for i, r in enumerate(contact['rows']) if r and not r['blocked']),
               key=cost, default=None)


def validate_trial(row, mode):
    # Every arm keeps the previous safety rules. The nolearn control retains
    # the V126 adjustment. Only the incremental V130 update is disabled.
    prior.validate_trial(row, 'full')
    for s in row['searches']:
        for q in s['review']:
            policy = q['update']
            active = mode != 'v128' and q['feasible'] and s['stroke'] in (1, 2)
            if active != (policy is not None):
                raise ValueError('Policy update on the wrong candidate or push')
            if active:
                before, delta = policy['parent_fee_m'], policy['update_m']
                if (abs(before) > .004000001 or abs(delta) > .002000001
                        or not isclose(q['learn_m'], before+delta, abs_tol=1.e-9)
                        or mode == 'nolearn' and delta != 0.):
                    raise ValueError('Incorrect V130 fee decomposition')
        if s['without_update'] != without_update(s):
            raise ValueError('V130 fixed-set price replay mismatch')
    for kind in ('preflight', 'servo'):
        last = None
        for f in row[kind]:
            a, b = f['primary'], f['valid_poses']
            acquire = (mode not in ('v128', 'noview') and a < 3 and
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
        if not 0. <= length <= 20.000001 or (mode in ('v128', 'noservo') and length > 1.e-6):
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
    burst = mode not in ('v128', 'nosync')
    if probe['extra'] != (2 if burst else 0) or (not burst and (
            any(probe['correction_mm']) or probe['error_mm'] != probe['top_error_mm']
            or probe['angle_deg'] != probe['top_angle_deg'])):
        raise ValueError('Unexpected consensus measurements')


def stats(values):
    """P95 of nonnegative measurements, including exact zeros."""
    x = sorted(v for v in values if v is not None)
    if not x:
        return dict(n=0, mean=None, median=None, p95=None, maximum=None)
    if any(not isfinite(v) or v < 0. for v in x):
        raise ValueError('Invalid magnitude')
    j, r = divmod(95*(len(x)-1), 100)
    upper = x[j] if not r else x[j] + r/100*(x[j+1]-x[j])
    return dict(n=len(x), mean=mean(x), median=median(x), p95=upper, maximum=x[-1])


def exposures(frames):
    requests = [f for f in frames if f['requested']]
    return dict(frames=len(frames), refreshed=len(requests),
                useful=sum(f['gained'] > 0 for f in requests),
                recovered_target=sum(0 in f['recovered'] for f in frames),
                recovered_xyz_mm=stats(v for f in requests for v in f['recovered_xyz_mm']),
                recovered_deg=stats(v for f in requests for v in f['recovered_deg']),
                top=sum(f['primary'] for f in frames),
                poses=sum(f['valid_poses'] for f in frames),
                gained=sum(f['gained'] for f in frames),
                empty_before=sum(f['primary'] == 0 for f in frames),
                empty_after=sum(f['valid_poses'] == 0 for f in frames),
                complete_before=sum(f['primary'] == 3 for f in frames),
                complete_after=sum(f['valid_poses'] == 3 for f in frames),
                ms_p95=p95([f['ms'] for f in frames]) if frames else None)


def fine_length(f):
    return hypot(f['fine_along_mm'], f['fine_left_mm'])


def fine_effect(rows):
    changes = [(i, f) for i, row in enumerate(rows) for f in row['servo'] if fine_length(f) > 1.e-6]
    return dict(frames=len(changes), layouts=len({i for i, f in changes}),
                strokes=len({(i, f['stroke']) for i, f in changes}),
                farther=sum(f['fine_along_mm'] > 1.e-6 for i, f in changes),
                shorter=sum(f['fine_along_mm'] < -1.e-6 for i, f in changes),
                lateral=sum(abs(f['fine_left_mm']) > 1.e-6 for i, f in changes),
                distance_mm=stats(fine_length(f) for i, f in changes))


def arm(rows):
    second = [s for r in rows for s in r['searches'] if s['stroke'] == 1]
    groups = [[r['planning_ms'][k] for r in rows if len(r['planning_ms']) > k] for k in range(5)]
    probe = [r['probe'] for r in rows]
    pre = [f for r in rows for f in r['preflight']]
    servo = [f for r in rows for f in r['servo']]
    return dict(
        calls=[dict(count=len(g), slow=sum(v >= 80. for v in g), p95_ms=p95(g) if g else None)
               for g in groups],
        changed_proposals=sum(s['without_update'] != s['descent128']['proposed']
                              for r in rows for s in r['searches'] if s.get('descent128')),
        second_searches=len(second), second_verified=stats(s['verified'] for s in second),
        second_evaluated=stats(s['evaluated'] for s in second),
        extra_probe_frames=sum(p['extra'] for p in probe),
        target_error_mm=stats(p['error_mm'][0] for p in probe),
        target_angle_deg=stats(p['angle_deg'][0] for p in probe),
        target_top_angle_deg=stats(p['top_angle_deg'][0] for p in probe),
        top_error_mm=stats(v for p in probe for v in p['top_error_mm']),
        error_mm=stats(v for p in probe for v in p['error_mm']),
        correction_mm=stats(v for p in probe for v in p['correction_mm']),
        preflight=exposures(pre), servo=exposures(servo),
        correction=stats(f['correction_mm'] for f in servo), fine=fine_effect(rows),
        changed_strokes=sum(len({f['stroke'] for f in r['servo'] if f['correction_mm'] > 1.e-6})
                            for r in rows),
        target_seen=sum(f['target_deg'] is not None for f in servo),
        target_servo_degrees=stats(f['target_deg'] for f in servo),
        target_servo_xyz_mm=stats(f['target_xyz_mm'] for f in servo))


def focus(cases, modes):
    """Equal measured probe prefixes are counted once in physical totals."""
    seen = set()
    ticks = 0
    for c in cases:
        head = c[modes[0]]['probe']
        if head['sha256'] in seen:
            raise ValueError('Duplicate probe across starts')
        seen.add(head['sha256'])
        for m in modes[1:]:
            p = c[m]['probe']
            if any(head[k] != p[k] for k in ('sha256', 'ticks', 'command', 'top_error_mm', 'top_angle_deg')):
                raise ValueError('Different physical probe or initial view across matched arms')
        ticks += head['ticks']
    rows = [r[m] for r in cases for m in modes]
    copies = len(modes)-1
    shared = dict(probes=len(seen), ticks=ticks, scored_copies=copies*len(seen),
                  physical_ticks=sum(r['physics_ticks'] for r in rows)-copies*ticks,
                  physical_pushes=sum(len(r['strokes']) for r in rows)-copies*len(seen),
                  max_restore_abs=max(r['probe']['restore_max_abs'] for r in rows))
    return dict(shared_probe=shared, by_mode={m:arm([r[m] for r in cases]) for m in modes})
