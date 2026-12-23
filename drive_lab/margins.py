"""Measure the effect of yaw transfer on the gap to a different Franka command."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from .score_protocol import changes, verify_cases


def margin(search):
    """Compare action costs after collapsing all continuations sharing the first action."""
    if search['deployed'] != 'full':
        raise ValueError('Expected a V80 decision')
    toggles = changes(search)
    if not toggles:
        return None
    prices = {}
    for f in search['review']:
        if not f['feasible']:
            continue
        command = tuple(f['first'])
        prev = prices.setdefault(command, {})
        for k in ('full', 'v74'):
            prev[k] = min(prev.get(k, float('inf')), f['costs'][k]*1000.)
    chosen = prices.pop(tuple(search['issued']))
    if not prices:
        return None
    # Keep the V80 action as the reference. A negative V74 gap favors another command.
    gaps = {k:min(p[k] for p in prices.values())-chosen[k] for k in chosen}
    if gaps['full'] < 0 or (gaps['v74'] < 0 and not toggles['v74']['command']):
        raise ValueError('Inconsistent cost ordering')
    return dict(stroke=search['stroke']+1, changed=toggles['v74']['command'],
                margin_mm=gaps['full'], difference_mm=abs(gaps['full']-gaps['v74']))


def summary(records):
    moved = [r['difference_mm'] for r in records if r['difference_mm'] > 1.e-6]
    return dict(choices=len(records), switched=sum(r['changed'] for r in records),
                median_margin_mm=median(r['margin_mm'] for r in records) if records else None,
                gap_moves=len(moved), median_nonzero_shift_mm=median(moved) if moved else None,
                max_shift_mm=max(moved, default=0.))


def report(root):
    study = json.loads((root/'scores/paired.json').read_bytes())
    verify_cases(study, 'paired')
    rows = [row for c in study['cases'] for s in c['full']['searches'] if (row := margin(s))]
    return dict(all=summary(rows), by_push={k:summary([r for r in rows if r['stroke']==k])
                                           for k in range(2, 6)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    print(json.dumps(report(cli.parse_args().root), indent=2, allow_nan=False))
