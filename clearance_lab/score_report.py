"""Check V64 from published score tables using only Python's standard library."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from itertools import combinations
import json
from math import isclose
from pathlib import Path

from budget_lab.score_report import recount
from continual_lab.score_report import _require, discordant, predictions
from .score_protocol import DESIGN, finish, verify_cases


def check(rows, summary):
    """Recount the standard placement and sensor metrics, then the V64 diagnostics."""
    stages = recount(rows, summary)
    for r, stage in zip(rows, stages, strict=True):
        fourth = r['strokes'][3] if len(r['strokes']) >= 4 else None
        pending = fourth is not None and fourth['miss_mm'] > 10. and fourth['cumulative_peak_mm'] <= 20.
        stage['pending'] = pending
        for field, queue in (('possible', 'best_queue_mm'), ('selected', 'selected_queue_mm')):
            error = r['after']['4'][queue]
            stage[field] = pending and error is not None and error <= 10.
    for key in ('pending', 'possible', 'selected'):
        _require(sum(s[key] for s in stages) == summary['terminal'][key], 'terminal '+key)
    probes = [r['probe'] for r in rows if r['probe']['executed']]
    _require(len(probes) == summary['probe']['executed'], 'probe count')
    _require(sum(p['modified'] for p in probes) == summary['probe']['changed'], 'modified probes')
    _require(sum(p['shift_mm'] < 10. for p in probes) == summary['probe']['short_motion'], 'probe motion')
    _require(sum(p['any_early'] for p in probes) == summary['probe']['any_early'], 'early contact')
    _require(sum(p['descent'] for p in probes) == summary['probe']['target_descent'], 'descent')
    _require(sum(p['target_ns'] >= 1. for p in probes) == summary['probe']['high_ns'], 'probe impulse')
    _require(Counter(map(finish, rows)) == summary['finish'], 'outcome of fifth push')
    if 'reach' in summary:
        for i in range(1, 5):
            searches = [(s, r['success']) for r in rows for s in r['searches'] if s['stroke'] == i]
            entries = [(s['adjustments']['reach'], ok) for s, ok in searches if s['queue_length']]
            stats = summary['reach'][str(i+1)]
            _require(len(searches) == stats['searches'], 'reach searches')
            for field in ('extra_rays', 'allowed', 'adaptive'):
                _require(sum(s[field] for s, _ in searches) == stats[field], field)
            _require(sum(s.get('reach_changed', False) for s, _ in searches) == stats['changed'],
                     'reach command changes')
            cal = stats['calibration']
            _require(len(entries) == cal['n'] and sum(ok for _, ok in entries) == cal['successes'],
                     'terminal outcomes')
            if entries:
                _require(all(0. <= p <= 1. for p, _ in entries), 'reach probability')
                _require(isclose(sum(p for p, _ in entries)/len(entries), cal['mean_probability']),
                         'mean reach probability')
                brier = sum((p-ok)**2 for p, ok in entries)/len(entries)
                _require(isclose(brier, cal['brier'], abs_tol=1.e-12), 'reach calibration')
    return stages


def block_report(block, data, totals):
    verify_cases(data, block)
    families, _, modes = DESIGN[block]
    rows = data['cases']
    export = [dict(family=r['split'], case=r['case']) for r in rows]
    passes = {}
    for mode in modes:
        stats = data[mode]
        trials = [r[mode] for r in rows]
        passes[mode] = [r['success'] for r in trials]
        checkpoints = check(trials, stats)
        for family in families:
            check([r[mode] for r in rows if r['split'] == family], data['cohorts'][family][mode])
        if mode != 'v46':
            predictions(trials, stats['same_action'])
        for item, r, stages in zip(export, trials, checkpoints, strict=True):
            totals.update(trials=1, strokes=len(r['strokes']), physics_ticks=r['physics_ticks'],
                          decisions=len(r['planning_ms']), servo_updates=len(r['servo']))
            for k in ('success', 'category', 'final_mm', 'peak_mm', 'shortfall_mm'):
                item[mode+'_'+k] = r[k]
            item[mode+'_opening_contact'] = r['probe'].get('any_early')
            item[mode+'_probe_changed'] = r['probe']['modified']
            item[mode+'_fifth_result'] = finish(r)
            item[mode+'_short_after_four'] = r['after']['4']['short_over_10']
            item.update({mode+'_'+k: v for k, v in stages.items()})
        print(f"{block:6s} {mode:9s} {stats['terminal']['through_four']} through push four, "
              f"{stats['successes']}/{len(trials)} passed, {stats['progress']['short_final']} short, "
              f"search P95 {stats['search']['p95_ms']:.2f} ms")
    for a, b in combinations(modes, 2):
        counts, p = discordant(passes[a], passes[b])
        record = data['paired'][f'{a}_vs_{b}']
        _require(all(record[k] == v for k, v in counts.items()) and isclose(p, record['exact_mcnemar_p']),
                 f'{a} vs {b}')
    return export


def report(root, csv=None):
    def read(key):
        return json.loads((root/'scores'/f'{key}.json').read_bytes())
    totals = Counter()
    main = read('paired')
    pairs = block_report('paired', main, totals)
    block_report('ablate', read('ablate'), totals)
    _require(dict(totals) == read('replay')['total'], 'replay totals')
    summary = read('summary')
    for mode in ('v46', 'full'):
        _require(main[mode] == summary[mode], mode+' headline')
    target = summary['targets']
    _require((main['full']['successes'] >= 71) == target['at_least_65_percent']
             and (main['full']['search']['p95_ms'] < 100.) == target['search_p95_under_100_ms'],
             'primary goals')
    if csv:
        with csv.open('x', encoding='utf8', newline='') as f:
            writer = DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    print(f"Checked {totals['trials']} executions and {totals['decisions']} decisions")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--csv', type=Path)
    report(**vars(parser.parse_args()))
