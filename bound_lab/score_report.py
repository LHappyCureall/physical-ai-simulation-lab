"""Recount V84 placements, all seven fixed-pool rankings and the frozen V78 control."""
from argparse import ArgumentParser
import json
from math import isclose
from pathlib import Path

from continual_lab.score_report import _require
from cycle_lab import score_report as cycle
from stage_lab import score_report as stage
from .score_protocol import (DESIGN, INTERVENTIONS, approach, capacity, changes, sensitivity,
                             handoffs, spin_effect,
                             verify_cases)


def check(rows, summary):
    export = stage.check(rows, summary)
    _require(approach(rows) == summary['approach'], 'clearance and measured contact')
    for r, item in zip(rows, export, strict=True):
        for j in range(2, 6):
            event = r['post_probe'][j-2] if len(r['post_probe']) >= j-1 else {}
            item[f'push_{j}_gap_mm'] = event.get('gap_mm')
            item[f'push_{j}_descent'] = event.get('descent')
    if 'generation' not in summary:
        return export
    _require(capacity(rows) == summary['capacity'], 'fourth-push residual classification')
    _require(handoffs(rows) == summary['handoffs'], 'pending fourth-push accounting')
    if any(s['deployed']!='noreach' for r in rows for s in r['searches']):
        _require(summary['handoffs']['pending']['layouts']==summary['last_push']['pending'],
                 'all pending layouts audited')
    if 'spin_effect' in summary:
        _require(spin_effect(rows)==summary['spin_effect'], 'V82 change in gap to distinct rival')
    info = summary['rerank']
    _require(sensitivity(rows) == info['overall'], 'fixed-pool choices')
    for k in range(2, 6):
        _require(sensitivity(rows, k) == info['by_push'][str(k)], 'fixed-pool choices by push')
    for r, item in zip(rows, export, strict=True):
        decisions = {s['stroke']+1:s for s in r['searches']}
        for k in range(2, 6):
            s = decisions.get(k)
            impact = changes(s) if s else {}
            for variant in INTERVENTIONS:
                item[f'push_{k}_{variant}_changed'] = impact[variant]['command'] if impact else None
            for key in ('drive_rays', 'drive_selected', 'unsafe_removed', 'observed_residual_mm',
                        'v77_residual_mm'):
                item[f'push_{k}_{key}'] = s.get(key) if s else None
            for key in ('capacity_mm', 'residual_mm', 'drive_cost_m', 'guard_cost_m'):
                item[f'push_{k}_{key}'] = s['adjustments'][key] if impact else None
            if impact:
                _require(all(isclose(x, y, abs_tol=1.e-7)
                             for x, y in zip(s['issued'], r['actions'][k-1], strict=True)),
                         'command actually issued')
                _require(isclose(s['adjustments']['clearance_mm'], r['post_probe'][k-2]['gap_mm'],
                                 abs_tol=1.e-6), 'separating-axis gap')
    return export


def block_report(block, data, totals):
    _require('spin_effect' in data['full'], 'V82 distinct-command comparison')
    result = stage.block_report(block, data, totals, design=DESIGN, verify=verify_cases, checker=check)
    for mode in DESIGN[block][2]:
        if mode == 'v46':
            continue
        for r in data['cases']:
            for s in r[mode]['searches']:
                _require(s['deployed'] == mode, 'deployed mode')
                _require(0 <= s['drive_rays'] <= 12 and s['unsafe_removed'] >= 0,
                         'candidate generation and filtering')
                if mode == 'noreach':
                    _require(not s['drive_rays'] and not s['drive_selected'], 'inverse drive disabled')
                if mode == 'norisk':
                    _require(not s['unsafe_removed'], 'approach screening disabled')
    return result


def check_reference(main, forecasts):
    """Run the same endpoint checks with the frozen V78 errors as the before column."""
    def baseline(step):
        values = {key.replace('_reference_', '_before_'): v for key, v in step.items()
                  if '_reference_' in key}
        _require(len(values) == 3, 'V78 reference errors')
        return dict(step, **values)

    def window(w):
        return dict(w, steps=[baseline(x) for x in w['steps']])

    cases = [dict(c, windows=[window(w) for w in c['windows']]) for c in forecasts['cases']]
    comparison = dict(forecasts['reference'], cases=cases, matching_prefix=forecasts['matching_prefix'])
    return cycle.check_rollout(main, 'full', comparison)


def report(root, csv=None):
    data = json.loads((root/'rollout.json').read_bytes())
    main = json.loads((root/'scores/paired.json').read_bytes())
    _require(check_reference(main, data['paired']['full']) == data['targets'], 'V78 paired population')
    cycle.report(root, csv, design=DESIGN, audit_block=block_report)
    print('Pending layouts after four strokes', main['full']['handoffs'])
    print('Switching V82 to V78', main['full']['spin_effect'])
    effect = main['full']['rerank']['overall']
    print('Fixed-pool first-command changes on', effect['selected'], 'decisions',
          {k: v['commands'] for k, v in effect['changed'].items() if k != 'full'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--csv', type=Path)
    report(**vars(parser.parse_args()))
