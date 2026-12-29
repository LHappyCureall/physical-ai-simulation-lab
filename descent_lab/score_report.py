"""Portable V128 recount. Uses only the Python 3.10+ standard library."""
from argparse import ArgumentParser
from csv import DictWriter
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from continual_lab.score_report import discordant
from cycle_lab.score_report import check_rollout
from tandem_lab.score_report import check_reference
from .score_protocol import (BASELINE, DESIGN, TEST, aggregate, compare_live, counts,
                             reference_uncertainty, rotation_targets, stability, targets,
                             uncertainty, validate_trial, verify_cases)


def fields(row):
    d = row['abort']
    first = row['crossing']
    out = {k: row[k] for k in ('success', 'status', 'final_mm', 'peak_mm', 'transverse_mm',
                                 'longitudinal_mm', 'first_breach_tick', 'physics_ticks', 'abort_ticks')}
    out.update(strokes=len(row['strokes']), crossing_phase=first and first['phase'],
               first_breach_push=first and first['push'], abort_peak_mm=d and d['peak_mm'],
               preflight=len(row['preflight']), retreats=sum(f['retreat'] for f in row['preflight']),
               servo_updates=len(row['servo']), max_tilt_deg=max(row['tip']['peak_deg']))
    for i in range(5):
        out[f'call{i+1}_ms'] = row['planning_ms'][i] if i < len(row['planning_ms']) else None
        prefix = f'push{i+1}_'
        stroke = row['strokes'][i] if i < len(row['strokes']) else {}
        for k in ('miss_mm', 'peak_mm', 'descend_mm', 'descent_ns'):
            out[prefix+k] = stroke.get(k)
        search = next((r for r in row['searches'] if r['stroke'] == i), {})
        review = search.get('descent128') or {}
        chosen = review.get('selected')
        for k in ('prior', 'proposed', 'selected'):
            out[prefix+k] = review.get(k)
        out[prefix+'checks'] = len(review['checks']) if review else None
        out[prefix+'retreats'] = sum(f['retreat'] for f in review['checks']) if review else None
        out[prefix+'min_gap_mm'] = min(review['rows'][chosen]['gap_mm']) if chosen is not None else None
        out[prefix+'tip45'] = review['rows'][chosen]['p45'] if chosen is not None else None
    return out


def cohort(rows, modes, data):
    if data['layouts'] != len(rows):
        raise ValueError('Incorrect number of layouts')
    for m in modes:
        expected = aggregate([r[m] for r in rows])
        recorded = data[m]
        clock = dict(recorded['all_calls'])
        low, high = clock.pop('p95_ci95_ms')
        if (not 0. < low <= high or expected != dict(recorded, all_calls=clock)):
            raise ValueError('Mismatch in recorded outcomes or times for '+m)
    for a, b in combinations(modes, 2):
        q = data['paired'][a+'_vs_'+b]
        tally, p = discordant([r[a]['success'] for r in rows], [r[b]['success'] for r in rows])
        gain = (tally['gained']-tally['lost'])/len(rows)
        if (any(q[k] != v for k, v in tally.items())
                or not isclose(p, q['exact_mcnemar_p'], abs_tol=1.e-12)
                or not isclose(gain, q['success']['improvement'], abs_tol=1.e-12)):
            raise ValueError('Mismatched paired wins and losses')


def block_report(block, data, logs=None):
    verify_cases(data, block)
    families, _, modes = DESIGN[block]
    rows = data['cases']
    for r in rows:
        for m in modes:
            validate_trial(r[m], m)
    cohort(rows, modes, data)
    for family in families:
        group = [r for r in rows if r['split'] == family]
        cohort(group, modes, data['cohorts'][family])
        if logs is not None and counts([r[m] for r in group for m in modes]) != logs[block+'/'+family]:
            raise ValueError('Camera replay coverage mismatch')
    for m in modes:
        q = data[m]
        print(f"{block} {m}: {q['successes']}/{len(rows)} passes, {q['breaches']} breaches, "
              f"{q['descent']['retreats']} retreats, planning P95 {q['all_calls']['p95_ms']:.2f} ms")
    return [r[m] for r in rows for m in modes]


def report(root, csv=None):
    def read(key):
        return json.loads((root/'scores'/f'{key}.json').read_bytes())

    summary, replay = read('summary'), read('replay')
    if set(replay['blocks']) != {b+'/'+s for b in TEST for s in DESIGN[b][0]}:
        raise ValueError('Wrong replay roster')
    forecast = json.loads((root/'rollout.json').read_bytes())
    runs, pairs = [], []
    for block in TEST:
        study = read(block)
        runs.extend(block_report(block, study, replay['blocks']))
        if block == 'paired':
            for key in ('layouts', *BASELINE, 'paired'):
                if summary[key] != study[key]:
                    raise ValueError('Paired summary mismatch')
            if summary['targets'] != targets(study['full'], study['v124']):
                raise ValueError('Incorrect control target verdict')
            if csv:
                for case in study['cases']:
                    record = dict(family=case['split'], case=case['case'])
                    for m in BASELINE:
                        record.update({m+'_'+k: v for k, v in fields(case[m]).items()})
                    pairs.append(record)
        for m in DESIGN[block][2]:
            q = forecast[block][m]
            result = check_rollout(study, m, q)
            if (check_reference(study, m, q) != result or uncertainty(q['cases']) != q['uncertainty']
                    or reference_uncertainty(q['cases']) != q['uncertainty_reference']
                    or compare_live(study, m, q['cases']) != q['online_estimates']):
                raise ValueError('Mismatched forecast populations or online decisions')
            if block == 'paired' and m == 'full':
                if forecast['targets'] != rotation_targets(q['all']['4']):
                    raise ValueError('Incorrect rotation verdict')
                print('Four-step orientation', stability(q))
    if summary['all_runs'] != aggregate(runs) or replay['total'] != counts(runs):
        raise ValueError('Incomplete sensor replay coverage')
    if csv:
        with csv.open('x', encoding='utf8', newline='') as f:
            writer = DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    print('Verified', replay['total'])


START = """from argparse import ArgumentParser
from pathlib import Path
import sys
import zipfile
from descent_lab.score_report import report

cli = ArgumentParser(description='Check the V128 results and optionally export 108 pairs.')
cli.add_argument('--csv', type=Path)
with zipfile.ZipFile(sys.argv[0]) as z:
    report(zipfile.Path(z), cli.parse_args().csv)
"""
README = """# V128 offline review

Use Python 3.10 or newer. Run python -I -S v128-review.zip or append --csv pairs.csv
for a new file. Extract inspect.html for an interactive comparison of the paired trials.

The bundle recounts 108 pairs and 72 ablations. It checks physical outcome labels,
withdrawals, preflight decisions, selected costs and matched forecast windows against
the saved scores. The complete repository is needed for RGB-D reconstruction, simulator
replay, bootstrapping and training. Qualification and branch trials are separate.

Read https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/DESCENT_RESULTS.md
for the experiment. The code license and data terms are in LICENSE and docs/REUSE.md.
"""


def archive(root, dest):
    """Package score tables, inherited protocol checks and a single-file viewer."""
    root = Path(root)
    report(root)
    repo = Path(__file__).resolve().parents[1]
    files = {'__main__.py': START.encode(), 'README.md': README.encode(),
             'LICENSE': (repo/'LICENSE').read_bytes()}
    files['docs/REUSE.md'] = (repo/'docs/REUSE.md').read_bytes().replace(b'\r\n', b'\n')
    for name in ['rollout.json', 'inspect.html', *(f'scores/{k}.json' for k in (*TEST, 'summary', 'replay'))]:
        files[name] = (root/name).read_bytes()
    packages = ('descent', 'guard', 'finale', 'reserve', 'rescue', 'vector', 'tandem', 'lateral',
                'relay', 'recovery', 'bound', 'stage', 'cycle', 'fork', 'clearance', 'budget',
                'terminal', 'continual')
    for package in packages:
        folder = package+'_lab/'
        files[folder+'__init__.py'] = b''
        for source in ('score_protocol.py', 'score_report.py'):
            if source == 'score_report.py' and package in ('guard', 'relay', 'recovery', 'bound', 'stage'):
                continue
            path = repo/folder/source
            if path.is_file():
                files[folder+source] = path.read_bytes().replace(b'\r\n', b'\n')
    with ZipFile(dest, 'w') as bundle:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            bundle.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--csv', type=Path)
    options.add_argument('--archive', type=Path)
    args = parser.parse_args()
    if args.archive:
        archive(args.root, args.archive)
    else:
        report(args.root, args.csv)
