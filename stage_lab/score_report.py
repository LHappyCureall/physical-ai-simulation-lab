"""Recount V76 matches, staged decisions and timings with standard Python."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

from cycle_lab import score_report as cycle
from continual_lab.score_report import _require
from .score_protocol import (DESIGN, FIXED, LEVELS, last_push, post_probe_contacts,
                             shared_pending, staging, verify_cases)


def check(rows, summary):
    export = cycle.check(rows, summary)
    _require(post_probe_contacts(rows) == summary['post_probe_contacts'], 'later hand contact')
    for row, item in zip(rows, export, strict=True):
        item['post_probe_descent_contacts'] = sum(r['descent'] for r in row['post_probe'])
        item['max_post_probe_descent_ns'] = max((r['descent_ns'] for r in row['post_probe']), default=None)
    final = last_push(rows)
    _require(summary['last_push'] == final, 'fifth-call funnel')
    for a, b in [('pending', 'pending'), ('actions', 'fifth'), ('pending_with_hit', 'possible'),
                 ('recovered', 'recovered')]:
        _require(final[a] == summary['terminal'][b], 'physical checkpoint '+a)
    if 'generation' not in summary:
        return export
    searches = [s for r in rows for s in r['searches']]
    _require(staging(searches) == summary['staging']['overall'], 'backward decisions')
    for k in range(1, 5):
        group = [s for s in searches if s['stroke'] == k]
        _require(staging(group) == summary['staging']['by_push'][str(k+1)], 'staging at push '+str(k+1))
    for level in LEVELS:
        times = [s['planning_ms'] for s in searches if s['budget_level'] == level]
        cycle.timing(times, summary['budgets'][level])
    for row, entry in zip(rows, export, strict=True):
        indexed = {s['stroke']+1:s for s in row['searches']}
        for k in range(2, 6):
            step = indexed.get(k, {})
            entry[f'push_{k}_budget'] = step.get('budget_level')
            if k in (3, 4):
                for key in ('stage_changed', 'selected_lanes', 'observed_lanes', 'selected_body',
                            'staging_rays', 'move_rays', 'staging_selected', 'move_selected'):
                    entry[f'push_{k}_{key}'] = step.get(key)
    return export


def block_report(block, data, totals, *, design=DESIGN, verify=verify_cases, checker=check):
    result = cycle.block_report(block, data, totals, design=design, verify=verify, checker=checker)
    for mode in design[block][2]:
        if mode == 'v46':
            continue
        for case in data['cases']:
            for s in case[mode]['searches']:
                level = s['budget_level']
                _require(level in LEVELS and (level == 'fixed') == (mode == FIXED), 'budget control')
                active = s['stroke'] in (2, 3) and mode != 'noback'
                _require(s['backward'] is active, 'backward control')
                if not active:
                    _require(not (s['staging_rays'] or s['move_rays'] or s.get('selected_lanes')
                                  or s.get('stage_changed')), 'staging in an inactive decision')
    for a, b in combinations(design[block][2], 2):
        _require(shared_pending(data['cases'], a, b) == data['paired'][f'{a}_vs_{b}']['both_pending'],
                 'pending layouts common to both arms')
    return result


def report(root, csv=None):
    cycle.report(root, csv, design=DESIGN, audit_block=block_report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--csv', type=Path)
    report(**vars(parser.parse_args()))
