"""Recount V68 layout outcomes and search deadlines with standard Python."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from itertools import combinations
import json
from math import isclose
from pathlib import Path

from clearance_lab.score_report import check as earlier
from continual_lab.score_report import _require, discordant, p95, predictions
from .score_protocol import DESIGN, fifth, finish, targets, verify_cases


def check(rows, summary):
    stages = earlier(rows, summary)
    times = []
    for r, stage in zip(rows, stages, strict=True):
        last = fifth(r)
        stage['fifth_ms'] = last['planning_ms'] if last else None
        if last:
            times.append(last['planning_ms'])
        stage['fifth_feasible'] = last['allowed'] if last else None
        stage['best_fifth_mm'] = r['after']['4']['best_queue_mm']
    work = summary['work']['by_push']['5']
    timing = work['search']
    _require(work['executed'] == sum(s['fifth'] for s in stages), 'fifth executions')
    _require(timing['decisions'] == len(times) and
             timing['at_least_100_ms'] == sum(t >= 100. for t in times), 'fifth denominator')
    if times:
        q = p95(times)
        _require(isclose(q, timing['p95_ms']) and (q < 100.) == timing['p95_under_100_ms'], 'fifth P95')
    else:
        _require(timing['p95_ms'] is None and timing['p95_under_100_ms'] is None, 'empty fifth P95')
    if 'switches' in summary:
        changes = [s['switches'] for r in rows for s in r['searches'] if s['queue_length']]
        total = summary['switches']['overall']
        _require(total['decisions'] == len(changes), 'sensitivity denominator')
        for key in ('fork', 'reach', 'learn', 'network'):
            _require(total['changed'][key] == sum(s[key] for s in changes), key+' ranking changes')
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
        fifth_time = stats['work']['by_push']['5']['search']
        value = 'n/a' if fifth_time['p95_ms'] is None else f"{fifth_time['p95_ms']:.2f} ms"
        print(f"{block:6s} {mode:9s} {stats['terminal']['through_four']} through push four, "
              f"{stats['successes']}/{len(trials)} passed, {stats['progress']['short_final']} short, "
              f"search P95 {stats['search']['p95_ms']:.2f} ms, "
              f"fifth P95 {value} on {fifth_time['decisions']} searches")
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
    _require(summary['targets'] == targets(main['full']), 'primary targets')
    _require(summary['paired'] == main['paired'], 'paired layout changes')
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
