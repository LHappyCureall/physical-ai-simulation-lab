"""Build and run a portable V160 report with a fixed-shortlist credit check."""
import argparse
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from math import dist, isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import steady_review as earlier

SCENES = earlier.SCENES
base = earlier.base
TOL = 1.e-7
EXPERTS = ('joint', 'damped', 'guard')


def switches(streams):
    """Only count changes within the same stroke. A reset is not a switch."""
    counts = dict.fromkeys(EXPERTS, 0)
    total = 0
    for stream in streams:
        active = None
        for mode in stream:
            if mode not in EXPERTS:
                raise ValueError('Unknown feedback policy')
            total += int(active is not None and active != mode)
            counts[mode] += 1
            active = mode
    return dict(**{k+'_updates':v for k,v in counts.items()}, within_push_switches=total)


def extract(log, actions):
    """Store the third decision with and without the learned value fee.

    The policy always executed the actual command. The old ordering is a
    local comparison on its recorded shortlist, never another trial.
    """
    from brake_lab.utility import charge
    if len(actions) != len(log['events']) or actions != log['actions']:
        raise ValueError('Wrong issued commands')
    if len(log['plans']) < 3:
        if len(actions) >= 3:
            raise ValueError('Missing third plan')
        return None
    plan = log['plans'][2]
    d = plan.get('descent128')
    if not d or not any(r and not r['blocked'] for r in d['rows']):
        if len(actions) >= 3 or plan['commands']:
            raise ValueError('Unreviewed third action')
        return None
    pool = plan['horizon']['finalists']
    candidates = []
    for i, row in enumerate(d['rows']):
        if not row or row['blocked']:
            continue
        prior = row['total_m']-row['rl_m']+charge(row['rl'], True)
        candidates.append(dict(index=i, updated=row['total_m'], prior=prior,
                               action=pool[i]['commands'][0]))
    issued = actions[2] if len(actions) >= 3 else None
    if (plan['commands'][0] if plan['commands'] else None) != issued:
        raise ValueError('Plan differs from recorded action')
    return dict(options=candidates, proposed=d['proposed'], selected=d['selected'], issued=issued)


def rank(record):
    """Rebuild a choice using the stored costs, including planner stops and vetoes."""
    if record is None:
        return None
    options = record['options']
    by_id = {r['index']: r for r in options}
    if (not options or len(by_id) != len(options)
            or any(type(i) is not int or i < 0 for i in by_id)
            or list(by_id) != sorted(by_id)):
        raise ValueError('Invalid shortlist')
    for c in options:
        if (len(c['action']) != 5 or c['action'][-1] <= 0.
                or not all(map(isfinite, [*c['action'], c['prior'], c['updated']]))):
            raise ValueError('Invalid candidate')
    old = min(options, key=lambda r: r['prior'])
    new = min(options, key=lambda r: r['updated'])
    selected = record['selected']
    if (new['index'] != record['proposed']
            or (selected is not None and selected not in by_id)
            or (selected is not None) != (record['issued'] is not None)
            or selected is not None and by_id[selected]['action'] != record['issued']):
        raise ValueError('Inconsistent selected or issued command')
    moved = any(abs(a-b) > TOL for a, b in zip(old['action'], new['action'], strict=True))
    # Different candidates can share the exact same first push. Count only
    # distinct first commands that survived the approach checks and were sent.
    return dict(before=old, after=new, reranked=new['index'] != old['index'],
                replaced=bool(moved and selected == new['index']),
                separation_mm=1000.*dist(new['action'][:4], old['action'][:4]),
                duration_ms=1000.*(new['action'][4]-old['action'][4]))


def recount(cases, radius=10., limit=20.):
    rows = earlier.recount(cases, radius, limit)
    for row, c in zip(rows, cases, strict=True):
        if len(c['experts']) != len(c['full']['effects']) or c['experts'][0]:
            raise ValueError('Inconsistent policy clock')
        row.update(switches(c['experts']))
        result = rank(c['decision3'])
        calls = c['full']['searches']
        changed = calls[1]['rl_changed'] if len(calls) > 1 else None
        if ((result['reranked'] if result else None) != changed
                or (len(c['full']['effects']) >= 3) !=
                   (result is not None and c['decision3']['issued'] is not None)):
            raise ValueError('Third push disagrees with the paired score')
        row.update(push3_reviewed=result is not None, push3_reranked=bool(changed),
                   push3_replaced=bool(result and result['replaced']),
                   push3_preferred=result['before']['index'] if result else None,
                   push3_proposed=result['after']['index'] if result else None,
                   push3_issued=c['decision3']['selected'] if result else None,
                   push3_delta_mm=result['separation_mm'] if result else None,
                   push3_delta_ms=result['duration_ms'] if result else None)
    return rows


def summary(cases, rows, scene=None):
    values = earlier.summary(cases, rows, scene)
    group = [r for r in rows if scene is None or r['split'] == scene]
    changes = [r for r in group if r['push3_replaced']]
    values.update(reviewed=sum(r['push3_reviewed'] for r in group),
                  reranked=sum(r['push3_reranked'] for r in group), replacements=len(changes),
                  gains_on_changes=sum(r['paired_change'] == 1 for r in changes),
                  losses_on_changes=sum(r['paired_change'] == -1 for r in changes))
    return values


def build(root, dest):
    """Verify the measurements against the full records before packing a small archive."""
    import numpy as np
    with TemporaryDirectory() as folder:
        table = Path(folder)/'measurements.zip'
        with redirect_stdout(StringIO()):
            earlier.build(root, table)
        with ZipFile(table) as archive:
            cases = json.loads(archive.read('results.json'))
            files = {'tools/__init__.py': b'', 'tools/steady_review.py':archive.read('__main__.py'),
                     'tools/belief_review.py':archive.read('tools/belief_review.py')}
    for case in cases:
        stem = root/'paired'/case['split']/f"full-{case['case']:03d}"
        log = json.loads(stem.with_suffix('.json').read_text(encoding='utf8'))
        case['experts'] = [[e['expert'] for e in group] for group in log['events']]
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
            case['decision3'] = extract(log, z['actions'].tolist())
    rows = recount(cases)
    for scene in SCENES:
        summary(cases, rows, scene)
    files['results.json'] = json.dumps(cases, allow_nan=False, separators=(',', ':')).encode()
    files['__main__.py'] = Path(__file__).read_bytes().replace(b'\r\n', b'\n')
    with ZipFile(dest, 'x') as archive:
        for name, buf in files.items():
            archive.writestr(ZipInfo(name), buf, compress_type=ZIP_DEFLATED)
    print(sha256(dest.read_bytes()).hexdigest())


def show(group, values):
    earlier.show(group, values)
    print('Push 3 decisions with valid options', values['reviewed'], 'reranked', values['reranked'],
          'distinct commands issued after reranking', values['replacements'])
    print('Paired outcomes on those replacements', values['gains_on_changes'], 'gains,',
          values['losses_on_changes'], 'losses against V148')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build', type=Path, metavar='CAPTURES')
    cli.add_argument('--csv', type=Path)
    cli.add_argument('--goal-mm', type=float, default=10.)
    cli.add_argument('--drift-mm', type=float, default=20.)
    args = cli.parse_args()
    if args.build:
        build(args.build, Path('examples/v160-review.zip'))
        return
    with ZipFile(sys.argv[0]) as archive:
        cases = json.loads(archive.read('results.json'))
    rows = recount(cases, args.goal_mm, args.drift_mm)
    print('V148 versus experimental V160 (full) on recorded motions')
    print('Goal and peak neighbor displacement limits in mm', args.goal_mm, args.drift_mm)
    show('Overall', summary(cases, rows))
    print('Full pushes with interventions', *(k+'='+str(sum(r[k] for r in rows))
          for k in rows[0] if k.endswith('_pushes')))
    print('Full proposal changes', *(k+'='+str(sum(r[k] for r in rows)) for k in ('rl_changed', 'risk_changed')))
    print('Two-axis policy at exposures', *(k+'='+str(sum(r[k] for r in rows))
          for k in ('joint_updates', 'damped_updates', 'guard_updates', 'within_push_switches')))
    print('The local comparison changes only the value fee. The paired trials compare complete controllers.')
    for scene in SCENES:
        show(scene.title(), summary(cases, rows, scene))
    if args.csv:
        with args.csv.open('x', newline='', encoding='utf8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
