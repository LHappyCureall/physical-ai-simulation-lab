"""Recount V52 from the published score JSON using only the Python standard library."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from itertools import combinations
import json
from math import comb, isclose, isfinite
from pathlib import Path
from statistics import mean

SCHEDULE = {'paired': (54, ('v46', 'full')),
            'ablate': (4, ('noevent', 'norotation', 'noreplay', 'full'))}


def _require(ok, where):
    if not ok:
        raise ValueError(f'Inconsistent score in {where}')


def p95(times):
    """Linearly interpolated sample percentile."""
    values = sorted(times)
    _require(values and all(isfinite(x) and x > 0. for x in values), 'search times')
    i, r = divmod(95*(len(values)-1), 100)
    return values[i] if not r else values[i]+r/100*(values[i+1]-values[i])


def discordant(a, b):
    counts = Counter(zip(a, b, strict=True))
    gained, lost = counts[False, True], counts[True, False]
    n = gained+lost
    p = min(1., 2*sum(comb(n, j) for j in range(min(gained, lost)+1))/2**n)
    return dict(both=counts[True, True], neither=counts[False, False], gained=gained, lost=lost), p


def predictions(trials, summary):
    items = [s['same_action'] for t in trials for s in t['searches']
             if s['queue_length'] and s['body'] == 0]
    table = [[0]*3 for _ in range(3)]
    for s in items:
        p = s['event_p']
        _require(len(p) == 3 and min(p) >= 0. and isclose(sum(p), 1., abs_tol=1.e-6), 'probabilities')
        table[min(2, s['event_count'])][p.index(max(p))] += 1
    _require(len(items) == summary['strokes'] and table == summary['confusion'], 'event matrix')
    if items:
        accuracy = sum(table[i][i] for i in range(3))/len(items)
        _require(isclose(summary['accuracy'], accuracy), 'event accuracy')
        for unit in ('deg', 'mm'):
            for key in ('base', 'corrected'):
                value = mean(s[f'{key}_{unit}'] for s in items)
                _require(isclose(summary[unit][key], value, abs_tol=1.e-9), f'{unit} {key}')


def audit_block(block, study, totals):
    n, modes = SCHEDULE[block]
    rows = study['cases']
    ids = [(split, i) for split in ('low', 'high') for i in range(n)]
    _require([(r['split'], r['case']) for r in rows] == ids and study['layouts'] == 2*n, 'layout roster')
    passes, rows_csv = {}, [dict(split=s, case=i) for s, i in ids]
    for m in modes:
        info, trials = study[m], [c[m] for c in rows]
        goals = [r['final_mm'] <= 10. for r in trials]
        breaches = [r['peak_mm'] > 20. for r in trials]
        passes[m] = [ok and not bad for ok, bad in zip(goals, breaches)]
        _require(passes[m] == [r['success'] for r in trials], f'{m} physical labels')
        measured = [len(rows), sum(goals), sum(breaches), sum(passes[m])]
        _require(measured == [info[k] for k in ('trials', 'within_10_mm', 'breaches', 'successes')], m)
        t = [s['planning_ms'] for r in trials for s in r['searches']]
        cost = p95(t)
        _require(isclose(cost, info['search']['p95_ms']) and len(t) == info['search']['decisions']
                 and sum(x >= 120. for x in t) == info['search']['at_least_120_ms'], f'{m} timing')
        if m != 'v46':
            predictions(trials, info['same_action'])
        print(f'{block:6s} {m:10s} {sum(passes[m]):3d}/{len(rows)} passed, '
              f'{sum(breaches)} breaches, P95 {cost:.2f} ms from {len(t)} searches')
        for out, r in zip(rows_csv, trials):
            totals.update(dict(trials=1, strokes=len(r['strokes']), physics_ticks=r['physics_ticks'],
                               decisions=len(r['planning_ms']), servo_updates=len(r['servo'])))
            for key in ('success', 'category', 'final_mm', 'peak_mm', 'shortfall_mm'):
                out[m+'_'+key] = r[key]
    for a, b in combinations(modes, 2):
        pair = study['paired'][f'{a}_vs_{b}']
        counts, p = discordant(passes[a], passes[b])
        _require(all(pair[k] == n for k, n in counts.items())
                 and isclose(pair['exact_mcnemar_p'], p), f'{a} vs {b}')
        if block == 'paired':
            print(f"V52 gained {counts['gained']}, lost {counts['lost']}, exact paired p = {p:.5g}")
    return rows_csv


def report(root, csv=None):
    def read(name):
        return json.loads((root/'scores'/f'{name}.json').read_bytes())
    totals = Counter()
    pairs = audit_block('paired', read('paired'), totals)
    audit_block('ablate', read('ablate'), totals)
    _require(dict(totals) == read('replay')['total'], 'replay counts')
    print(f"Verified score tables for {totals['trials']} trials and {totals['decisions']} decisions")
    if csv:
        with csv.open('x', encoding='utf8', newline='') as f:
            writer = DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--csv', type=Path, help='Write paired layout outcomes to a new file')
    report(**vars(cli.parse_args()))
