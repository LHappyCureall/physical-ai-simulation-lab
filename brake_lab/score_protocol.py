"""Portable V144 protocol for paired risk, return and contact decisions."""
from collections import Counter
from statistics import mean
from math import dist

from descent_lab import score_protocol as prior
from pivot_lab.score_protocol import failure, first_change, policy, generated, offered, third
from phase_lab.score_protocol import phase, phase_metrics
from .score_checks import decisions, validate_trial
from focus_lab.score_protocol import (
    FAMILIES, PHASES, TEST, aggregate, counts, fine_effect, fine_length, focus,
    reference_uncertainty, rotation_targets, stability, stats, targets, uncertainty)

BASELINE = ('v140', 'full')
CONTROLS = ('nobrake', 'norl', 'nospin', 'norecover', 'full')
DESIGN = {'gate': (FAMILIES, 3, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}


def verify_schedule(bench, block):
    families, count, modes = DESIGN['paired' if block == 'smoke' else block]
    order, spec, generate = bench.protocol(block)
    if (tuple(bench.FAMILIES) != families or tuple(order) != modes or tuple(spec) != families
            or any(spec[s][1] != count or len(generate(s)) != count for s in families)):
        raise ValueError(f'Unexpected V144 {block} schedule')
    return families, modes, generate


def verify_cases(study, block):
    families, n, modes = DESIGN[block]
    expected = [(block, s, i) for s in families for i in range(n)]
    if (study['layouts'] != len(expected)
            or [(c['block'], c['split'], c['case']) for c in study['cases']] != expected
            or any(set(c) != {'block', 'split', 'case', *modes} for c in study['cases'])):
        raise ValueError(f'Missing, reordered or extra V144 {block} layout')


def compare_live(study, mode, cases):
    """V140 and nospin use the V139 forecast. Verify the selected forecast on each arm."""
    key = 'v124' if mode in ('v140', 'nospin') else 'full'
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
                              v140=failure(a), full=failure(b)))
    return dict(by_mode=by_mode, pairs=pairs)



def brake_events(row):
    """Classify each stroke using the first measurable change in requested travel."""
    events = []
    for k, samples in enumerate(row['events']):
        if not samples:
            continue
        indices = [i for i,e in enumerate(samples) if e['trim_mm'] > 1.e-6]
        first = samples[indices[0]] if indices else None
        onset = row['strokes'][k]['push_start']+first['tick'] if first else None
        crossing = row['first_breach_tick']
        lead = crossing-onset if onset is not None and crossing is not None else None
        events.append(dict(push=k+1, observations=len(samples),
                           alarms=sum(e['alarm'] for e in samples), latched=samples[-1]['latched'],
                           trimmed=len(indices), first_trim_tick=onset, lead_ticks=lead,
                           peak_trim_mm=max(e['trim_mm'] for e in samples)))
    return events


def recovery_options(row, k):
    """Count admissible first commands before hover, collapsing duplicate routes."""
    s = next((s for s in row['searches'] if s['stroke'] == k), None)
    review = s.get('descent128') if s else None
    if not review:
        return dict(choices=0, shift_mm=None, proposed_issued=False)
    commands = {tuple(q['first']) for q, f in zip(s['review'], review['rows'], strict=True)
                if q['feasible'] and f and not f['blocked']}
    proposed, prior = review['proposed'], s['without_recovery']
    if proposed is None or prior is None:
        return dict(choices=len(commands), shift_mm=None, proposed_issued=False)
    a, b = (s['review'][i]['first'] for i in (proposed, prior))
    shift = 1000.*max(dist(a[:2], b[:2]), dist(a[2:4], b[2:4]))
    return dict(choices=len(commands), shift_mm=shift,
                proposed_issued=k < len(row['actions']) and proposed == review['selected'])


def brake_metrics(rows):
    per_trial = [brake_events(r) for r in rows]
    episodes = [e for events in per_trial for e in events]
    trimmed = [e for e in episodes if e['trimmed']]
    changed = [(r,next(e for e in events if e['trimmed'])) for r,events in zip(rows,per_trial)
               if any(e['trimmed'] for e in events)]
    leads = [e['lead_ticks'] for r,e in changed if e['lead_ticks'] is not None]
    sizes = [e['trim_mm'] for row in rows for samples in row['events'] for e in samples
             if e['trim_mm'] > 1.e-6]
    recovery = [(k,r,entry) for r in rows for k,entry in enumerate(r['recovery']) if entry]
    active = [(k,r,entry) for k,r,entry in recovery if entry['active']]
    choices = [recovery_options(r,k) for k,r,_ in active]
    recovered = [r for r in rows if any(entry and entry['active'] for entry in r['recovery'])]
    return dict(samples=sum(e['observations'] for e in episodes),
                alarms=sum(e['alarms'] for e in episodes),
                alarm_strokes=sum(e['alarms']>0 for e in episodes),
                latched_strokes=sum(e['latched'] for e in episodes),
                trimmed_strokes=len(trimmed), trimmed_frames=len(sizes),
                trimmed_layouts=len(changed), trimmed_passes=sum(r['success'] for r,e in changed),
                trimmed_breaches=len(leads), before_crossing=sum(t > 0 for t in leads),
                at_or_after_crossing=sum(t <= 0 for t in leads),
                no_trim_breaches=sum(r['peak_mm']>20. for r in rows)-len(leads),
                trim_mm=stats(sizes), triggers=sum(e['trigger'] for _,_,e in recovery),
                active=len(active), changed=sum(e['changed'] for _,_,e in active),
                executed=sum(k < len(r['actions']) for k,r,_ in active),
                no_choice=sum(o['choices']==0 for o in choices),
                single_choice=sum(o['choices']==1 for o in choices),
                multiple_choices=sum(o['choices']>1 for o in choices),
                contact_changes=sum((o['shift_mm'] or 0.)>1. for o in choices),
                changed_issued=sum((o['shift_mm'] or 0.)>1. and o['proposed_issued'] for o in choices),
                recover_layouts=len(recovered), recover_passes=sum(r['success'] for r in recovered),
                recover_breaches=sum(r['peak_mm']>20. for r in recovered))


def brake(cases, modes):
    return dict(by_mode={m:brake_metrics([c[m] for c in cases]) for m in modes})
