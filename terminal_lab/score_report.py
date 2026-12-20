"""Independently recount V56 scores and terminal transitions with standard Python."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictWriter
from itertools import combinations
import json
from math import isclose, isfinite

from pathlib import Path
from continual_lab.score_report import _require, discordant, p95, predictions


def labels(r):
    """Recover pass labels from raw per-stroke summaries, including early stops."""
    n = len(r['strokes'])
    _require(0 <= n <= 5 and isfinite(r['final_mm']) and isfinite(r['peak_mm']), 'trajectory')
    ok = r['final_mm'] <= 10. and r['peak_mm'] <= 20.
    if n == 5:
        fourth = r['strokes'][3]
        through = fourth['miss_mm'] <= 10. and fourth['cumulative_peak_mm'] <= 20.
    else:
        through = ok
    _require(ok == r['success'] and through == r['after']['4']['passed'], 'pass labels')
    return dict(through_four=through, recovered=ok and not through, lost=through and not ok,
                retained=through and ok, fifth=n == 5)


def audit(block, study, count, modes, totals):
    rows = study['cases']
    ids = [(s, i) for s in ('low', 'high') for i in range(count)]
    _require([(r['split'], r['case']) for r in rows] == ids and study['layouts'] == 2*count, block)
    results = [dict(split=s, case=i) for s, i in ids]
    passes = {}
    for m in modes:
        stats, trials = study[m], [c[m] for c in rows]
        checkpoints = [labels(r) for r in trials]
        for field in checkpoints[0]:
            _require(sum(c[field] for c in checkpoints) == stats['terminal'][field], field)
        passes[m] = [t['success'] for t in trials]
        _require(sum(passes[m]) == stats['successes'] and len(rows) == stats['trials'], m)
        _require(sum(t['peak_mm'] > 20. for t in trials) == stats['breaches'], 'breach count')
        times = [s['planning_ms'] for t in trials for s in t['searches']]
        delay = p95(times)
        _require(isclose(delay, stats['search']['p95_ms']) and len(times) == stats['search']['decisions']
                 and sum(t >= 120. for t in times) == stats['search']['at_least_120_ms'], 'timing')
        if m != 'v46':
            predictions(trials, stats['same_action'])
            matrix = stats['same_action']['confusion']
            single = stats['onset']['classes']['one']
            _require(single['observed'] == sum(matrix[1]) and single['correct'] == matrix[1][1],
                     'single-onset recall')
        for out, t, checkpoint in zip(results, trials, checkpoints):
            totals.update(trials=1, physics_ticks=t['physics_ticks'], strokes=len(t['strokes']),
                          servo_updates=len(t['servo']), decisions=len(t['planning_ms']))
            for key in ('category', 'success', 'peak_mm', 'final_mm', 'shortfall_mm'):
                out[m+'_'+key] = t[key]
            out.update({m+'_'+k: v for k, v in checkpoint.items()})
        late = stats['terminal']
        print(f"{block:6s} {m:9s} {late['through_four']} after four, +{late['recovered']} "
              f"-{late['lost']} = {sum(passes[m])}/{len(trials)}, search P95 {delay:.2f} ms")
    for a, b in combinations(modes, 2):
        changes, p = discordant(passes[a], passes[b])
        pair = study['paired'][f'{a}_vs_{b}']
        _require(all(pair[k] == v for k, v in changes.items()) and isclose(pair['exact_mcnemar_p'], p),
                 f'{a} vs {b}')
    return results


def report(root, csv=None):
    def read(name):
        return json.loads((root/'scores'/f'{name}.json').read_bytes())
    totals = Counter()
    pairs = audit('paired', read('paired'), 54, ('v46', 'full'), totals)
    audit('ablate', read('ablate'), 4, ('noback', 'noonset', 'uniform', 'noupdate', 'full'), totals)
    _require(dict(totals) == read('replay')['total'], 'replay coverage')
    if csv:
        with csv.open('x', encoding='utf8', newline='') as f:
            writer = DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    print(f"Verified scores from {totals['trials']} trials and {totals['decisions']} decisions")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--csv', type=Path)
    report(**vars(parser.parse_args()))
