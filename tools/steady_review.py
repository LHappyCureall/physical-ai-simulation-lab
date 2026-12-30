"""Build or run the portable V156 review of matched Franka trajectories."""
import argparse
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import belief_review as base


SCENES = ('low', 'high', 'west', 'east')


def recount(cases, radius=10., limit=20.):
    """Extend V152's measurement checks with per-case attribution and latency."""
    rows = base.review(cases, radius, limit)
    for row, case in zip(rows, cases, strict=True):
        for arm in base.MODES:
            for order in (2, 3):
                calls = case[arm]['profile']
                row[f'{arm}_call{order}_ms'] = calls[order-1] if len(calls) >= order else None
            row[arm+'_breach'] = row[arm+'_peak_mm'] > limit
        row['paired_change'] = int(row['full_pass'])-int(row['v148_pass'])
    return rows


def summary(cases, rows, scene=None):
    """Return actual recorded comparisons. A changed tolerance never changes a command."""
    selected = [i for i, row in enumerate(rows) if scene is None or row['split'] == scene]
    if not selected or len(cases) != len(rows):
        raise ValueError('Missing scene or unmatched recordings')
    result = dict(layouts=len(selected))
    for arm in base.MODES:
        calls = [ms for i in selected for ms in cases[i][arm]['profile']]
        stats = dict(passes=sum(rows[i][arm+'_pass'] for i in selected),
                     breaches=sum(rows[i][arm+'_breach'] for i in selected),
                     calls=len(calls), p95=base.p95(calls))
        for order in (2, 3):
            times = [t for i in selected if (t := rows[i][f'{arm}_call{order}_ms']) is not None]
            stats[f'call{order}'] = dict(n=len(times), p95=base.p95(times) if times else None)
        result[arm] = stats
    errors = [a for i in selected if (a := rows[i]['four_step_deg']) is not None]
    result.update(gained=sum(rows[i]['paired_change'] == 1 for i in selected),
                  lost=sum(rows[i]['paired_change'] == -1 for i in selected),
                  windows=len(errors), mean_deg=mean(errors) if errors else None,
                  under_ten=sum(a < 10. for a in errors), severe=sum(a > 30. for a in errors))
    return result


def build(root, dest):
    """Run the same raw-trace checks as V152. Embed the checker for isolated Python."""
    with TemporaryDirectory() as folder:
        table = Path(folder)/'measured.zip'
        with redirect_stdout(StringIO()):
            base.build(root, table)
        with ZipFile(table) as archive:
            payload = archive.read('results.json')
            checks = archive.read('__main__.py')
    cases = json.loads(payload)
    rows = recount(cases)
    for scene in SCENES:
        summary(cases, rows, scene)
    files = {'__main__.py':Path(__file__).read_bytes().replace(b'\r\n', b'\n'),
             'tools/__init__.py':b'', 'tools/belief_review.py':checks, 'results.json':payload}
    with ZipFile(dest, 'x') as archive:
        for name, buf in files.items():
            archive.writestr(ZipInfo(name), buf, compress_type=ZIP_DEFLATED)
    print(sha256(dest.read_bytes()).hexdigest())


def show(group, values):
    def display(v, places=2):
        return 'n/a' if v is None else f'{v:.{places}f}'
    print(group, 'layouts', values['layouts'], 'gained', values['gained'], 'lost', values['lost'])
    for name in base.MODES:
        a = values[name]
        print(name, 'passes', a['passes'], 'of', values['layouts'], 'breaches', a['breaches'],
              'P95', display(a['p95']), 'ms over', a['calls'], 'calls')
        print('    Decision P95 in ms', *(f"{i}={display(a[f'call{i}']['p95'])} (n={a[f'call{i}']['n']})"
                                            for i in (2, 3)))
    print('Full four-step rotation over', values['windows'], 'windows, mean',
          display(values['mean_deg'], 3), 'deg, under 10 deg', values['under_ten'],
          'above 30 deg', values['severe'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, metavar='CAPTURES')
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--goal-mm', type=float, default=10.)
    parser.add_argument('--drift-mm', type=float, default=20.)
    args = parser.parse_args()
    if args.build:
        build(args.build, Path('examples/v156-review.zip'))
        return
    with ZipFile(sys.argv[0]) as archive:
        cases = json.loads(archive.read('results.json'))
    rows = recount(cases, args.goal_mm, args.drift_mm)
    print('V148 versus experimental V156 (full) on recorded motions')
    print('Goal and peak neighbor displacement limits in mm', args.goal_mm, args.drift_mm)
    show('Overall', summary(cases, rows))
    print('Full pushes with interventions', *(k+'='+str(sum(r[k] for r in rows))
          for k in rows[0] if k.endswith('_pushes')))
    print('Full proposal changes', *(k+'='+str(sum(r[k] for r in rows)) for k in ('rl_changed', 'risk_changed')))
    for scene in SCENES:
        show(scene.title(), summary(cases, rows, scene))
    if args.csv:
        with args.csv.open('x', newline='', encoding='utf8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
