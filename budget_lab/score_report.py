"""Check V60 from published score tables using only Python's standard library."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from itertools import combinations
import json
from math import isclose
from pathlib import Path

from continual_lab.score_report import _require, discordant, p95, predictions
from terminal_lab.score_report import labels
from .score_protocol import DESIGN, verify_cases


def recount(trials, stats):
    records = [labels(t) for t in trials]
    for k in records[0]:
        _require(sum(x[k] for x in records) == stats['terminal'][k], k)
    third = [t['strokes'][2] if len(t['strokes']) >= 3 else None for t in trials]
    through = [t['success'] if x is None else x['miss_mm'] <= 10. and x['cumulative_peak_mm'] <= 20.
               for x, t in zip(third, trials)]
    progress = dict(through_three=sum(through),
                    gained_four=sum(not ok and x['through_four'] for ok, x in zip(through, records)),
                    lost_four=sum(ok and not x['through_four'] for ok, x in zip(through, records)),
                    short_final=sum(t['longitudinal_mm'] < -10. for t in trials))
    for k, n in progress.items():
        _require(n == stats['progress'][k], k)
    _require(stats['trials'] == len(trials) and stats['successes'] == sum(t['success'] for t in trials)
             and stats['breaches'] == sum(t['peak_mm'] > 20. for t in trials), 'counts')
    searches = [s for t in trials for s in t['searches']]
    times = [s['planning_ms'] for s in searches]
    _require(stats['search']['decisions'] == len(times) and
             stats['search']['at_least_100_ms'] == sum(t >= 100. for t in times), 'deadline')
    if times:
        _require(isclose(p95(times), stats['search']['p95_ms']), 'P95')
    _require(stats['work']['overall']['proposed'] == sum(s['proposed'] for s in searches),
             'number of proposals')
    return records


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
        checkpoints = recount(trials, stats)
        for family in families:
            recount([r[mode] for r in rows if r['split'] == family], data['cohorts'][family][mode])
        if mode != 'v46':
            predictions(trials, stats['same_action'])
        for item, r, stages in zip(export, trials, checkpoints, strict=True):
            totals.update(trials=1, strokes=len(r['strokes']), physics_ticks=r['physics_ticks'],
                          decisions=len(r['planning_ms']), servo_updates=len(r['servo']))
            for k in ('success', 'category', 'final_mm', 'peak_mm', 'shortfall_mm'):
                item[mode+'_'+k] = r[k]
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
    target = read('summary')['targets']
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
