"""V76 study roster and common metrics used in the offline review."""
from cycle_lab.score_protocol import (BASELINE, CALLS, FAMILIES, IMPULSE_NS, TEST, call_types, fifth,
                                      finish, impulse_review, orientation_targets, targets)


FIXED = 'fixedbudget'
CONTROLS = ('noback', 'noworld', 'nolearn', FIXED, 'full')
DESIGN = {'qualify': (FAMILIES[:2], 6, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}


def roster(block):
    families, count, _ = DESIGN[block]
    return [(s, i) for s in families for i in range(count)]


def verify_schedule(bench, block):
    families, n, order = DESIGN[block]
    modes, splits, source = bench.protocol(block)
    if (tuple(bench.FAMILIES) != FAMILIES or tuple(modes) != order or tuple(splits) != families
            or any(splits[s][1] != n or len(source(s)) != n for s in families)):
        raise ValueError(f'Unexpected {block} roster or order')
    return families, order, source


def verify_cases(study, block):
    pairs = roster(block)
    if (study['layouts'] != len(pairs)
            or [(r['block'], r['split'], r['case']) for r in study['cases']] !=
               [(block, s, i) for s, i in pairs]):
        raise ValueError(f'Missing, duplicated or shuffled records in {block}')


LEVELS = ('light', 'normal', 'deep', 'fixed')


def pending(row):
    stage = row['after']['4']
    return stage['executed'] and not stage['breach'] and not stage['passed']


def last_push(rows):
    """Separate fifth callbacks, searches, strokes, forecasts and recoveries."""
    due = [r for r in rows if pending(r)]
    hits = [r for r in due if r['after']['4']['best_queue_mm'] is not None
            and r['after']['4']['best_queue_mm'] <= 10.]
    return dict(calls=sum(len(r['planning_ms']) == 5 for r in rows),
                searches=sum(fifth(r) is not None for r in rows),
                actions=sum(len(r['strokes']) == 5 for r in rows),
                pending=len(due), pending_with_search=sum(fifth(r) is not None for r in due),
                pending_with_action=sum(len(r['strokes']) == 5 for r in due),
                pending_with_hit=len(hits), recovered_with_hit=sum(r['success'] for r in hits),
                recovered=sum(r['success'] for r in due))


def shared_pending(cases, left, right):
    """These layouts share a task, but their states can differ by push four."""
    both = [c for c in cases if pending(c[left]) and pending(c[right])]
    return dict(layouts=len(both), left_recovered=sum(c[left]['success'] for c in both),
                right_recovered=sum(c[right]['success'] for c in both))


def post_probe_contacts(rows):
    """Separate later contacts from the opening-probe metric."""
    strokes = [r['post_probe'] for r in rows]
    if any(len(q) != max(0, len(r['strokes'])-1) for q, r in zip(strokes, rows)):
        raise ValueError('Missing post-probe hand reading')
    events = [event for group in strokes for event in group]
    return dict(executed=len(events), early=sum(t['early'] for t in events),
                descent=sum(t['descent'] for t in events),
                descent_layouts=sum(any(t['descent'] for t in group) for group in strokes),
                descent_neighbor=sum(t['neighbor'] for t in events),
                max_descent_ns=max((t['descent_ns'] for t in events), default=None))


def staging(searches):
    enabled = [s for s in searches if s['backward']]
    chosen = [s for s in enabled if s['queue_length']]
    scored = [s for s in chosen if s['observed_lanes'] is not None]
    errors = [s['selected_lanes']-s['observed_lanes'] for s in scored]
    predicted = [s for s in scored if s['selected_lanes'] > 0]
    matched = {key:sum(s[key] for s in enabled) for kind in ('staging', 'move')
               for key in (kind+'_reviewed', kind+'_feasible', kind+'_selected')}
    return dict(searches=len(searches), backward=len(enabled), selected=len(chosen),
                staging_rays=sum(s['staging_rays'] for s in enabled),
                move_rays=sum(s['move_rays'] for s in enabled),
                stage_changed=sum(s['stage_changed'] for s in chosen),
                selected_with_lanes=sum(s['selected_lanes'] > 0 for s in chosen),
                selected_moves=sum(s['selected_body'] != 0 for s in chosen),
                lane_count=sum(s['selected_lanes'] for s in chosen),
                measured=len(scored), overpredicted=sum(e > 0 for e in errors),
                lanes_mae=sum(map(abs, errors))/len(scored) if scored else None,
                predicted_open=len(predicted),
                false_open=sum(s['observed_lanes'] == 0 for s in predicted),
                false_blocked=sum(s['selected_lanes'] == 0 < s['observed_lanes'] for s in scored),
                levels={k:sum(s['budget_level'] == k for s in searches) for k in LEVELS}, **matched)
