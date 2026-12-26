"""V84 study schedule, fixed-candidate reranking and approach safety metrics.

This module runs in the standard-library review archive as well as the full audit.
"""
from math import isfinite

from stage_lab.score_protocol import (BASELINE, FAMILIES, TEST, last_push, pending,
                                      post_probe_contacts, roster, targets, verify_cases)

CONTROLS = ('noreach', 'noworld', 'nolearn', 'norisk', 'full')
DESIGN = {'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}
# The last two are offline analyses on the same candidate set. "bare" disables
# V81 and V82. "v78" replaces V82 alone, retaining its frozen predecessor.
INTERVENTIONS = (*CONTROLS, 'bare', 'v78')
MARGIN_MM = 6.


def verify_schedule(bench, block):
    if block not in DESIGN:
        raise ValueError('Unknown V84 block')
    families, n, order = DESIGN[block]
    modes, splits, source = bench.protocol(block)
    if (tuple(bench.FAMILIES) != FAMILIES or tuple(modes) != order or tuple(splits) != families
            or any(splits[s][1] != n or len(source(s)) != n for s in families)):
        raise ValueError(f'Unexpected {block} roster or order')
    return families, order, source


def winners(pool):
    """Greedy feasible argmins, with ties resolved by original review order."""
    for f in pool:
        if (type(f['feasible']) is not bool or type(f['body']) is not int or f['body'] not in range(3)
                or len(f['first']) != 5 or not all(map(isfinite, f['first']))
                or set(f['costs']) != set(INTERVENTIONS) or not all(map(isfinite, f['costs'].values()))):
            raise ValueError('Malformed fixed-pool record')
    feasible = [j for j, f in enumerate(pool) if f['feasible']]
    return {mode: min(feasible, key=lambda j: pool[j]['costs'][mode], default=None)
            for mode in INTERVENTIONS}


def changes(search):
    """Keep queue, first-command and contacted-body changes separate."""
    pool, mode = search['review'], search['deployed']
    choice = winners(pool)
    j = choice[mode]
    if (len(pool) != search['verified'] or sum(f['feasible'] for f in pool) != search['allowed']
            or j != search['selected_index'] or (j is None) != (not search['queue_length'])):
        raise ValueError('Logged decision and fixed-pool review disagree')
    if j is None:
        return {}
    if pool[j]['body'] != search['selected_body'] or pool[j]['first'] != search['issued']:
        raise ValueError('The recorded winner does not match the issued motion')
    return {name: dict(queue=i != j, command=pool[i]['first'] != pool[j]['first'],
                       body=pool[i]['body'] != pool[j]['body']) for name, i in choice.items()}


def sensitivity(rows, push=None):
    searches = [[s for s in r['searches'] if push is None or s['stroke']+1 == push] for r in rows]
    records = [[changes(s) for s in group] for group in searches]
    issued = [r for group in records for r in group if r]
    groups = [s for group in searches for s in group]
    result = dict(searches=len(groups), selected=len(issued), layouts=sum(any(g) for g in records),
                  drive_rays=sum(s['drive_rays'] for s in groups),
                  unsafe_removed=sum(s['unsafe_removed'] for s in groups),
                  **{k: sum(s[k] for s in groups)
                     for k in ('drive_reviewed', 'drive_feasible', 'drive_selected')})
    result['changed'] = {mode: dict(
        queues=sum(r[mode]['queue'] for r in issued),
        commands=sum(r[mode]['command'] for r in issued),
        bodies=sum(r[mode]['body'] for r in issued),
        layouts=sum(any(r[mode]['command'] for r in group if r) for group in records))
        for mode in INTERVENTIONS}
    return result


def approach(rows):
    """Contact on descent is observed from impulses. Clearance comes from the preceding image."""
    events = [e for row in rows for e in row['post_probe']]
    if any(not isfinite(e['gap_mm']) or not isfinite(e['descent_ns']) for e in events):
        raise ValueError('Invalid approach measurement')
    def subset(shots):
        return dict(actions=len(shots), contacts=sum(e['descent'] for e in shots),
                    neighbors=sum(e['neighbor'] for e in shots),
                    impulse_ns=sum(e['descent_ns'] for e in shots))
    below = [e for e in events if e['gap_mm'] < MARGIN_MM-1.e-7]
    clear = [e for e in events if e['gap_mm'] >= MARGIN_MM-1.e-7]
    return dict(min_gap_mm=min((e['gap_mm'] for e in events), default=None),
                margin_mm=MARGIN_MM, below=subset(below), clear=subset(clear))


def capacity(rows):
    """Use only the decision before push four for grouping, then count true recoveries."""
    events = []
    for row in rows:
        for s in row['searches']:
            if s['stroke'] != 3 or not s['queue_length'] or s['deployed'] == 'noreach':
                continue
            predicted, measured = s['adjustments']['residual_mm'], s['observed_residual_mm']
            if (not isfinite(predicted) or predicted < 0.
                    or (measured is not None and (not isfinite(measured) or measured < 0.))):
                raise ValueError('Invalid residual travel estimate')
            events.append((predicted, measured, pending(row), row['success']))
    measured = [(p, m) for p, m, _, _ in events if m is not None]
    def group(near):
        cases = [ok for p, _, due, ok in events if due and (p <= 10.) == near]
        return dict(pending=len(cases), recovered=sum(cases))
    return dict(executed=len(events), measured=len(measured),
                mae_mm=sum(abs(p-m) for p, m in measured)/len(measured) if measured else None,
                false_open=sum(p <= 10. < m for p, m in measured),
                false_blocked=sum(m <= 10. < p for p, m in measured),
                within=group(True), beyond=group(False))



def handoffs(rows):
    """V81 prediction, next search and actual goal on the same unresolved states."""
    records = []
    for row in rows:
        if not pending(row):
            continue
        fourth = [s for s in row['searches'] if s['stroke']==3 and s['queue_length']]
        if len(fourth)!=1:
            raise ValueError('Missing fourth stroke for pending layout')
        fourth = fourth[0]
        if fourth['deployed']=='noreach':
            continue
        predicted = fourth['adjustments']['residual_mm']
        old = fourth['v77_residual_mm']
        if not isfinite(old) or old < 0.:
            raise ValueError('Invalid frozen V77 residual')
        feasible = row['after']['4']['best_queue_mm']
        issued = len(row['strokes'])==5
        reached = row['success']
        if not isfinite(predicted) or predicted < 0. or (feasible is not None and not isfinite(feasible)):
            raise ValueError('Invalid terminal prediction')
        if reached and not issued:
            raise ValueError('Recovery without issuing the final stroke')
        records.append((predicted<=10., feasible is not None and feasible<=10., issued, reached, old<=10.))

    def counts(items):
        return dict(layouts=len(items), issued=sum(t[2] for t in items),
                    forecast_hit=sum(t[1] for t in items), recovered=sum(t[3] for t in items))

    return dict(pending=counts(records), within=counts([x for x in records if x[0]]),
                beyond=counts([x for x in records if not x[0]]),
                v77_within=counts([x for x in records if x[4]]),
                newly_rejected=counts([x for x in records if x[4] and not x[0]]),
                newly_accepted=counts([x for x in records if not x[4] and x[0]]),
                within_and_hit=counts([x for x in records if x[0] and x[1]]))


def spin_gap(search):
    """Measure movement in the cost gap to a distinct first action after restoring V78."""
    result = changes(search)
    if not result or search['deployed']!='full':
        return None
    groups = {}
    for f in search['review']:
        if not f['feasible']:
            continue
        prices = groups.setdefault(tuple(f['first']), {})
        for policy in ('v78','full'):
            prices[policy] = min(prices.get(policy, float('inf')), 1000.*f['costs'][policy])
    chosen = groups.pop(tuple(search['issued']))
    if not groups:
        return None
    gap = {m:min(p[m] for p in groups.values())-chosen[m] for m in chosen}
    if gap['full'] < 0. or (gap['v78']<0. and not result['v78']['command']):
        raise ValueError('Invalid gap to competing command')
    return dict(margin_mm=gap['full'], shift_mm=abs(gap['full']-gap['v78']),
                changed=result['v78']['command'])


def spin_effect(rows):
    """Paired prediction sensitivity with the current feasibility mask frozen."""
    from statistics import median
    tests = [g for r in rows for s in r['searches'] if (g:=spin_gap(s))]
    shifts = [r['shift_mm'] for r in tests if r['shift_mm']>1.e-6]
    return dict(choices=len(tests), changed=sum(r['changed'] for r in tests),
                median_margin_mm=median(r['margin_mm'] for r in tests) if tests else None,
                moved=len(shifts), median_nonzero_shift_mm=median(shifts) if shifts else None,
                max_shift_mm=max(shifts, default=0.))
