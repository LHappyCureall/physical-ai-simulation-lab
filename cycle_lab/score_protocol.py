"""Independent V72 test roster and definitions shared by the standard-library review."""

from math import isfinite
from statistics import median

from fork_lab.score_protocol import finish, fifth, targets as previous_targets

FAMILIES = ('low', 'high', 'west', 'east')
TEST = ('paired', 'ablate')
BASELINE = ('v46', 'full')
CONTROLS = ('nogen', 'noworld', 'nolearn', 'noadapt', 'full')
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


def targets(full):
    clock = full['all_calls']
    return dict(**previous_targets(full), all_calls=clock['decisions'],
                all_calls_p95_ms=clock['p95_ms'], all_calls_p95_under_100_ms=clock['p95_under_100_ms'])


def orientation_targets(four):
    """Undefined when the test has no executed four-step sequence."""
    n = four['windows']
    error = four['rotation_deg']['after'] if n else None
    return dict(four_step_windows=n, four_step_rotation_deg=error,
                four_step_yaw_deg=four['yaw_deg']['after'] if n else None,
                four_step_rotation_under_10_deg=error < 10. if n else None)


CALLS = ('probe', 'accepted', 'rejected', 'early_stop')
IMPULSE_NS = 5.


def impulse_review(cases, modes):
    """Post hoc check. Exclude the entire matched layout if any arm exceeds the cutoff."""
    flagged, retained = [], []
    for case in cases:
        outliers = []
        for mode in modes:
            p = case[mode]['probe']
            if not p['executed']:
                continue
            total, early = p['hand_ns'], p['early_ns']
            if (not isfinite(total) or not 0. <= early <= total+1.e-9 or p['target_ns'] > total+1.e-9
                    or (p['any_early'] and early <= 1.e-7)):
                raise ValueError('Inconsistent opening impulse')
            if total > IMPULSE_NS:
                outliers.append(mode)
        if outliers:
            flagged.append(dict(split=case['split'], case=case['case'], modes=outliers))
        else:
            retained.append(case)
    groups = {}
    for mode in modes:
        probes = [c[mode]['probe'] for c in cases if c[mode]['probe']['executed']]
        values = [p['hand_ns'] for p in probes]
        high = [p for p in probes if p['hand_ns'] > IMPULSE_NS]
        groups[mode] = dict(probes=len(probes), median_ns=median(values) if values else None,
            max_ns=max(values, default=None), above_cutoff=len(high),
            above_with_early=sum(p['any_early'] for p in high),
            above_with_target_descent=sum(p['descent'] for p in high),
            retained_successes=sum(c[mode]['success'] for c in retained))
    return dict(cutoff_ns=IMPULSE_NS, flagged=flagged, retained=len(retained), by_mode=groups)


def call_types(row):
    """Account for every recorded time, including terminal calls that issued no push."""
    n, times = len(row['strokes']), row['planning_ms']
    status = row['status']
    if (status not in ('planner stop', 'budget', 'lost pose') or (n == 5) != (status == 'budget')
            or n > 5 or len(times) != n+int(status == 'planner stop')
            or not all(isfinite(t) and t > 0. for t in times)):
        raise ValueError('Invalid planner call count, status or time')
    searches = {s['stroke']: s for s in row['searches']}
    if (len(searches) != len(row['searches']) or not set(searches).issubset(range(1, len(times)))
            or not set(range(1, n)).issubset(searches)):
        raise ValueError('Duplicate, missing or misplaced search')
    result = []
    for i, time in enumerate(times):
        if i == 0:
            kind = 'probe'
        elif i in searches:
            s = searches[i]
            if s['planning_ms'] != time or bool(s['queue_length']) != (i < n):
                raise ValueError('Search duration or execution flag mismatch')
            kind = 'accepted' if i < n else 'rejected'
        else:
            kind = 'early_stop'
        result.append((kind, time))
    return result
