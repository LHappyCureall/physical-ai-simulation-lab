"""Recount V72 layout outcomes and search deadlines with standard Python."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from fork_lab.score_report import check as earlier
from continual_lab.score_report import _require, discordant, p95, predictions
from .score_protocol import (CALLS, DESIGN, call_types, finish, impulse_review,
                             orientation_targets, targets, verify_cases)


def timing(times, info):
    _require(len(times) == info['decisions'], 'planner call denominator')
    _require(sum(t >= 100. for t in times) == info['at_least_100_ms'], 'calls at or above 100 ms')
    if times:
        q = p95(times)
        _require(isclose(q, info['p95_ms']) and (q < 100.) == info['p95_under_100_ms'], 'planner P95')
    else:
        _require(info['p95_ms'] is None and info['p95_under_100_ms'] is None, 'empty timing group')


def check(rows, summary):
    stages = earlier(rows, summary)
    times = {kind: [] for kind in CALLS}
    for r, stage in zip(rows, stages, strict=True):
        calls = call_types(r)
        for kind, ms in calls:
            times[kind].append(ms)
        stage['planner_calls'] = len(calls)
        stage['at_least_100_ms'] = sum(ms >= 100. for _, ms in calls)
        for j in range(5):
            stage[f'call_{j+1}_ms'] = calls[j][1] if j < len(calls) else None
    for kind in CALLS:
        timing(times[kind], summary['call_types'][kind])
    timing([t for values in times.values() for t in values], summary['all_calls'])
    if 'generation' in summary:
        searches = [s for r in rows for s in r['searches']]
        generation = summary['generation']['overall']
        for key in ('screened', 'kept', 'generated', 'library_selected', 'library_reviewed', 'library_feasible'):
            _require(sum(s[key] for s in searches) == generation[key], key)
        _require(sum(s['generated'] > 0 for s in searches) == generation['with_proposals'],
                 'number of searches with library proposals')
        _require(sum(s['gpu'] for s in searches) == generation['gpu_calls'], 'GPU candidate screens')
        _require(sum(s.get('world_changed', False) for s in searches) == generation['world_changed'],
                 'world cost changes')
    return stages


def block_report(block, data, totals, *, design=DESIGN, verify=verify_cases, checker=check):
    verify(data, block)
    families, _, modes = design[block]
    rows = data['cases']
    _require(impulse_review(rows, modes) == data['impulse_review'], 'opening impulse review')
    export = [dict(family=r['split'], case=r['case']) for r in rows]
    passes = {}
    for mode in modes:
        stats = data[mode]
        trials = [r[mode] for r in rows]
        passes[mode] = [r['success'] for r in trials]
        checkpoints = checker(trials, stats)
        for family in families:
            checker([r[mode] for r in rows if r['split'] == family], data['cohorts'][family][mode])
        if mode != 'v46':
            predictions(trials, stats['same_action'])
        for item, r, stages in zip(export, trials, checkpoints, strict=True):
            totals.update(trials=1, strokes=len(r['strokes']), physics_ticks=r['physics_ticks'],
                          decisions=len(r['planning_ms']), servo_updates=len(r['servo']))
            for k in ('success', 'category', 'final_mm', 'peak_mm', 'shortfall_mm'):
                item[mode+'_'+k] = r[k]
            item[mode+'_opening_contact'] = r['probe'].get('any_early')
            item[mode+'_opening_impulse_ns'] = r['probe'].get('hand_ns')
            item[mode+'_before_sweep_ns'] = r['probe'].get('early_ns')
            item[mode+'_probe_changed'] = r['probe']['modified']
            item[mode+'_fifth_result'] = finish(r)
            item[mode+'_short_after_four'] = r['after']['4']['short_over_10']
            item.update({mode+'_'+k: v for k, v in stages.items()})
        fifth_time = stats['work']['by_push']['5']['search']
        value = 'n/a' if fifth_time['p95_ms'] is None else f"{fifth_time['p95_ms']:.2f} ms"
        print(f"{block:6s} {mode:9s} {stats['terminal']['through_four']} through push four, "
              f"{stats['successes']}/{len(trials)} passed, {stats['progress']['short_final']} short, "
              f"all-call P95 {stats['all_calls']['p95_ms']:.2f} ms on {stats['all_calls']['decisions']} calls, "
              f"search P95 {stats['search']['p95_ms']:.2f} ms, "
              f"fifth P95 {value} on {fifth_time['decisions']} searches")
    for a, b in combinations(modes, 2):
        counts, p = discordant(passes[a], passes[b])
        record = data['paired'][f'{a}_vs_{b}']
        _require(all(record[k] == v for k, v in counts.items()) and isclose(p, record['exact_mcnemar_p']),
                 f'{a} vs {b}')
    return export


def verify_endpoints(entries, result):
    """Recount the windows, contributing layouts and orientation comparisons."""
    _require(len(entries) == result['windows'] and len({i for i, _ in entries}) == result['layouts'],
             'window or layout denominator')
    if not entries:
        return
    rows = [row for _, row in entries]
    for label, unit in (('yaw', 'deg'), ('rotation', 'deg'), ('xy', 'mm')):
        metric = result[label+'_'+unit]
        for key in ('before', 'after'):
            values = [r[f'{label}_{key}_{unit}'] for r in rows]
            _require(all(isfinite(v) and v >= 0. and (unit == 'mm' or v <= 180.000001)
                         for v in values), 'endpoint error')
            _require(isclose(mean(values), metric[key], abs_tol=1.e-10), label+' '+key)
        _require(isclose(metric['before']-metric['after'], metric['improvement'], abs_tol=1.e-10),
                 label+' improvement')
        if label == 'rotation':
            _require(sum(v < 10. for v in values) == metric['below_10_deg'], 'individual SO(3) passes')
            _require(sum(v >= 90. for v in values) == metric['at_least_90_deg'], 'large SO(3) errors')
            level = [r['level_deg'] for r in rows]
            _require(all(0. <= d <= 180.000001 for d in level)
                     and isclose(mean(level), metric['level_deg'], abs_tol=1.e-10),
                     'level-table orientation baseline')


def check_rollout(study, mode, report):
    """Recount every overlapping horizon from the per-action errors in the ZIP."""
    horizons = range(1, 5)
    groups = {g: {i: [] for i in horizons} for g in ('all', 'four_steps', 'repeat_contact')}
    prefixes = {str(i): 0 for i in horizons}
    for idx, (case, record) in enumerate(zip(study['cases'], report['cases'], strict=True)):
        _require(all(case[k] == record[k] for k in ('case', 'split')), 'rollout identity')
        n = len(case[mode]['strokes'])
        for k, window in zip(range(1, n), record['windows'], strict=True):
            _require(window['push'] == k+1 and 1 <= window['matching_prefix'] <= n-k, 'shared prefix')
            prior = 0
            for i, row in zip(range(1, n-k+1), window['steps'], strict=True):
                _require(row['horizon'] == i, 'rollout step')
                _require(row['contact_strokes'] in (prior, prior+1), 'repeated-contact count')
                prior = row['contact_strokes']
                prefixes[str(i)] += int(window['matching_prefix'] >= i)
                groups['all'][i].append((idx, row))
                if n-k == 4:
                    groups['four_steps'][i].append((idx, row))
                if prior >= 2:
                    groups['repeat_contact'][i].append((idx, row))
    _require(prefixes == report['matching_prefix'], 'shared command prefix lengths')
    for group, horizons in groups.items():
        for horizon, rows in horizons.items():
            verify_endpoints(rows, report[group][str(horizon)])
    four = report['all']['4']
    _require(four == report['four_steps']['4'], 'matched four-step windows')
    return orientation_targets(four)


def report(root, csv=None, *, design=DESIGN, audit_block=block_report):
    def read(key):
        return json.loads((root/'scores'/f'{key}.json').read_bytes())
    totals = Counter()
    main = read('paired')
    pairs = audit_block('paired', main, totals)
    controls = read('ablate')
    audit_block('ablate', controls, totals)
    _require(dict(totals) == read('replay')['total'], 'replay totals')
    summary = read('summary')
    for mode in ('v46', 'full'):
        _require(main[mode] == summary[mode], mode+' headline')
    _require(summary['targets'] == targets(main['full']), 'primary targets')
    _require(summary['paired'] == main['paired'], 'paired layout changes')
    _require(summary['impulse_review'] == main['impulse_review'], 'opening impulse sensitivity')
    forecasts = json.loads((root/'rollout.json').read_bytes())
    metrics = check_rollout(main, 'full', forecasts['paired']['full'])
    _require(metrics == forecasts['targets'], 'four-step targets')
    for mode in design['ablate'][2]:
        check_rollout(controls, mode, forecasts['ablate'][mode])
    print('Four-step forecasts', metrics)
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
