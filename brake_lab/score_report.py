"""Recount paired and ablation trials with Python 3.10+ and no extra dependencies."""
from argparse import ArgumentParser
from csv import DictWriter
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from cycle_lab.score_report import check_rollout
from focus_lab.score_report import check_cohort as check_base, coverage
from phase_lab.score_report import fields as base_fields
from tandem_lab.score_report import check_reference
from .score_protocol import (BASELINE, DESIGN, TEST, aggregate, brake, brake_events, compare_live, first_change, phase, pivot,
                             recovery_options, reference_uncertainty, rotation_targets, stability, targets,
                             uncertainty, validate_trial, verify_cases)


def fields(row):
    out = base_fields(row)
    timeline = {r['push']:r for r in brake_events(row)}
    for k in range(1, 5):
        prefix = f'push{k+1}_'
        stroke = timeline.get(k+1,{})
        for key in ('observations','alarms','latched','trimmed','first_trim_tick','lead_ticks','peak_trim_mm'):
            out[prefix+'brake_'+key] = stroke.get(key)
        search = next((s for s in row['searches'] if s['stroke'] == k), {})
        review = search.get('descent128') or {}
        i = review.get('selected')
        selected = review['rows'][i] if i is not None else {}
        out[prefix+'without_recovery'] = search.get('without_recovery')
        out[prefix+'recovery_fee_m'] = selected.get('recover_m')
        r = row['recovery'][k] if k < len(row['recovery']) else None
        for key in ('trigger', 'active', 'changed'):
            out[prefix+'recovery_'+key] = r[key] if r else None
        options = recovery_options(row,k) if r and r['active'] else {}
        for key in ('choices', 'shift_mm', 'proposed_issued'):
            out[prefix+'recovery_'+key] = options.get(key)
    return out


def check_cohort(rows, modes, data):
    check_base(rows, modes, data)
    if pivot(rows, modes) != data['pivot']:
        raise ValueError('Incorrect actor, outcome or steering summary')
    if phase(rows, modes) != data['phase']:
        raise ValueError('Incorrect contact, risk or return summary')
    if brake(rows, modes) != data['brake']:
        raise ValueError('Incorrect brake or recovery summary')


def block_report(block, data, logs=None):
    verify_cases(data, block)
    families, _, modes = DESIGN[block]
    rows = data['cases']
    for r in rows:
        for m in modes:
            validate_trial(r[m], m)
    check_cohort(rows, modes, data)
    for family in families:
        group = [r for r in rows if r['split'] == family]
        check_cohort(group, modes, data['cohorts'][family])
        if logs is not None and coverage([r[m] for r in group for m in modes]) != logs[block+'/'+family]:
            raise ValueError('Camera replay coverage mismatch')
    for m in modes:
        q = data[m]
        f = data['focus']['by_mode'][m]
        second = f['calls'][1]['p95_ms']
        timing = 'n/a' if second is None else f'{second:.2f} ms'
        print(f"{block} {m}   {q['successes']}/{len(rows)} passes, neighbor breaches {q['breaches']}, "
              f"P95 for decision two {timing}, all decisions {q['all_calls']['p95_ms']:.2f} ms")
    return [r[m] for r in rows for m in modes]


def report(root, csv=None):
    def read(key):
        return json.loads((root/'scores'/f'{key}.json').read_bytes())

    summary, replay = read('summary'), read('replay')
    if set(replay['blocks']) != {b+'/'+s for b in TEST for s in DESIGN[b][0]}:
        raise ValueError('Wrong replay roster')
    forecast = json.loads((root/'rollout.json').read_bytes())
    runs, pairs, probes = [], [], set()
    for block in TEST:
        study = read(block)
        runs.extend(block_report(block, study, replay['blocks']))
        for c in study['cases']:
            token = c['full']['probe']['sha256']
            if token in probes:
                raise ValueError('The same probe appears in multiple panels')
            probes.add(token)
        if block == 'paired':
            for key in ('layouts', *BASELINE, 'paired', 'focus', 'pivot', 'phase', 'brake'):
                if summary[key] != study[key]:
                    raise ValueError('Paired summary mismatch')
            if summary['targets'] != targets(study['full'], study['v140']):
                raise ValueError('Incorrect control target verdict')
            if csv:
                for case in study['cases']:
                    record = dict(family=case['split'], case=case['case'],
                                  first_over_1mm=first_change(case['v140'],case['full']))
                    for m in BASELINE:
                        record.update({m+'_'+k: v for k, v in fields(case[m]).items()})
                    pairs.append(record)
        elif (study['focus'] != summary['ablation_focus'] or study['layouts'] != summary['ablation_layouts']
              or study['pivot'] != summary['ablation_pivot'] or study['phase'] != summary['ablation_phase']
              or study['brake'] != summary['ablation_brake']):
            raise ValueError('Ablation summary mismatch')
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
    if summary['all_runs'] != aggregate(runs) or replay['total'] != coverage(runs):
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
from brake_lab.score_report import report

cli = ArgumentParser(description='Check the V144 results and optionally export 108 pairs.')
cli.add_argument('--csv', type=Path)
with zipfile.ZipFile(sys.argv[0]) as z:
    report(zipfile.Path(z), cli.parse_args().csv)
"""
README = """# V144 offline review

Use Python 3.10 or newer. Run python -I -S v144-review.zip or append --csv pairs.csv
for a new file. Each of 108 primary starts contributes one row with two arms.
The 60 physical controls run on 12 additional starts and are recounted separately.

The package checks physical outcomes, reported shared probe identities, timing,
recovered poses, brake events, recovery decisions, policy charges and matched
forecast windows from the published scores. Use the repository for replay of
the raw images, validation of shared trace hashes, training and bootstrapping.

Read https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/BRAKE_RESULTS.md
for the experiment. See LICENSE for code and docs/REUSE.md for data terms.
"""


def archive(root, dest):
    """Build a deterministic, self-contained executable ZIP from checked scores."""
    root = Path(root)
    report(root)
    repo = Path(__file__).resolve().parents[1]
    files = {'__main__.py': START.encode(), 'README.md': README.encode(),
             'LICENSE': (repo/'LICENSE').read_bytes()}
    files['docs/REUSE.md'] = (repo/'docs/REUSE.md').read_bytes().replace(b'\r\n', b'\n')
    for name in ['rollout.json', *(f'scores/{k}.json' for k in (*TEST, 'summary', 'replay'))]:
        files[name] = (root/name).read_bytes()
    files['phase_lab/score_checks.py'] = (repo/'phase_lab/score_checks.py').read_bytes().replace(b'\r\n', b'\n')
    files['brake_lab/score_checks.py'] = (repo/'brake_lab/score_checks.py').read_bytes().replace(b'\r\n', b'\n')
    packages = ('brake', 'phase', 'pivot', 'focus', 'descent', 'guard', 'finale', 'reserve', 'rescue', 'vector', 'tandem', 'lateral',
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
