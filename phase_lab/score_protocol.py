"""Portable V140 protocol for paired risk, return and contact decisions."""
from collections import Counter
from statistics import mean
from math import dist

from descent_lab import score_protocol as prior
from pivot_lab.score_protocol import failure, first_change, policy, generated, offered, third
from .score_checks import decisions, validate_trial
from focus_lab.score_protocol import (
    FAMILIES, PHASES, TEST, aggregate, counts, fine_effect, fine_length, focus,
    reference_uncertainty, rotation_targets, stability, stats, targets, uncertainty)

BASELINE = ('v136', 'full')
CONTROLS = ('norisk', 'norl', 'nospin', 'nodepth', 'full')
DESIGN = {'gate': (FAMILIES, 3, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}


def verify_schedule(bench, block):
    families, count, modes = DESIGN['paired' if block == 'smoke' else block]
    order, spec, generate = bench.protocol(block)
    if (tuple(bench.FAMILIES) != families or tuple(order) != modes or tuple(spec) != families
            or any(spec[s][1] != count or len(generate(s)) != count for s in families)):
        raise ValueError(f'Unexpected V140 {block} schedule')
    return families, modes, generate


def verify_cases(study, block):
    families, n, modes = DESIGN[block]
    expected = [(block, s, i) for s in families for i in range(n)]
    if (study['layouts'] != len(expected)
            or [(c['block'], c['split'], c['case']) for c in study['cases']] != expected
            or any(set(c) != {'block', 'split', 'case', *modes} for c in study['cases'])):
        raise ValueError(f'Missing, reordered or extra V140 {block} layout')


def compare_live(study, mode, cases):
    """V136 and nospin use the V135 forecast. Verify the selected forecast on each arm."""
    key = 'v124' if mode in ('v136', 'nospin') else 'full'
    rows = [dict(split=c['split'], case=c['case'], **{key:c[mode]}) for c in study['cases']]
    return prior.compare_live(dict(cases=rows), key, cases)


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
                              v136=failure(a), full=failure(b)))
    return dict(by_mode=by_mode, pairs=pairs)


def phase_metrics(rows):
    """Forecast scores use only issued contacts. Fee tests use the entire recorded shortlist."""
    searches = [s for row in rows for s in row['searches']]
    reviews = [s for s in searches if s.get('descent128')]
    candidates = [v for s in reviews for v in s['descent128']['rows'] if v]
    selected = []
    for row in rows:
        for s in row['searches']:
            d = s.get('descent128')
            if d and d['selected'] is not None:
                r = d['rows'][d['selected']]
                if 'phase' in r:
                    selected.append((r['phase'], row['strokes'][s['stroke']]))

    def mae(name):
        return mean(abs(p[name+'_mm']-q['phase_actual'][name]) for p,q in selected) if selected else None

    def xy(i, bodies):
        return mean(dist(p['xy_mm'][i][b], q['centers_mm'][i][b])
                    for p,q in selected for b in bodies) if selected else None

    def changed(term, *, contact):
        def identity(s, i):
            if i is None or not contact:
                return i
            q = s['review'][i]
            return q['body'], tuple(q['first'])
        return sum(identity(s, s['descent128']['proposed']) != identity(s, s['without_'+term])
                   for s in reviews)

    depth = [dict(Counter(str(s['depth']) for s in searches if s['stroke'] == k)) for k in range(5)]
    first = [sum(bool(r['crossing']) and r['crossing']['push'] == i for r in rows) for i in range(1,6)]
    return dict(reviews=len(reviews), candidates=len(candidates),
                vetoes=sum(r.get('risk_block', False) for r in candidates),
                risk_changes=changed('risk', contact=False), rl_changes=changed('rl', contact=False),
                risk_contacts=changed('risk', contact=True), rl_contacts=changed('rl', contact=True),
                selected=len(selected), approach_mae_mm=mae('approach'), push_mae_mm=mae('push'),
                lift_mae_mm=mae('lift'), settle_mae_mm=mae('settle'),
                peak_mae_mm=mean(abs(p['peak_mm']-q['peak_mm']) for p,q in selected) if selected else None,
                target_xy_mm=[xy(i, (0,)) for i in range(5)],
                neighbor_xy_mm=[xy(i, (1,2)) for i in range(5)],
                brier=mean((p['breach']-(q['peak_mm'] > 20.))**2 for p, q in selected) if selected else None,
                expected=sum(p['breach'] for p, q in selected),
                observed=sum(q['peak_mm'] > 20. for p, q in selected),
                first_breaches=first, depth_by_push=depth)


def phase(cases, modes):
    return dict(by_mode={m:phase_metrics([c[m] for c in cases]) for m in modes})
