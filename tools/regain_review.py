"""Build the V176 paired review ZIP or rescore its measurements offline."""
from argparse import ArgumentParser
import csv
from io import BytesIO
import json
from math import comb, floor, isfinite
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

SCENES = ('low', 'high', 'west', 'east')
MODES = ('v148', 'v172', 'full')
N = 27
FIELDS = ('braked', 'retimed', 'extra', 'topup', 'side', 'reranked', 'survived')


def percentile(values, q=.95):
    v = sorted(values)
    if not 0. <= q <= 1. or not v or not all(map(isfinite, v)):
        raise ValueError('Invalid observations or quantile')
    a = (len(v)-1)*q
    i = floor(a)
    return v[i]+(a-i)*(v[min(i+1, len(v)-1)]-v[i])


def verdict(measurement, goal, drift):
    values = (measurement['final_mm'], measurement['peak_mm'], goal, drift)
    if not all(isfinite(x) and x >= 0. for x in values):
        raise ValueError('Invalid metric')
    return values[0] <= goal and values[1] <= drift


def evaluate(rows, goal=10., drift=20.):
    keys = {(s, i) for s in SCENES for i in range(N)}
    if len(rows) != len(keys) or {(r['split'], r['case']) for r in rows} != keys:
        raise ValueError('Expected all 108 unique layouts')
    if len({r['probe'] for r in rows if r['probe']}) != len(keys):
        raise ValueError('Missing or duplicate physical probe')
    result = []
    for r in rows:
        row = {k: r[k] for k in ('split', 'case', 'first', *FIELDS, 'rotation_deg')}
        if (type(r['case']) is not int or r['first'] != MODES[r['case'] % len(MODES)]
                or type(r['braked']) is not bool or any(type(r[k]) is not int or r[k] < 0
                                                       for k in FIELDS[1:])
                or r['retimed'] > r['extra'] or r['survived'] > r['reranked']
                or any(r[k] > 4 for k in ('topup', 'side', 'reranked'))
                or (r['rotation_deg'] is not None and not 0. <= r['rotation_deg'] <= 180.)):
            raise ValueError('Invalid run order, event count or angle')
        for mode in MODES:
            data = r[mode]
            if (not 1 <= len(data['ms']) <= 5
                    or not all(isfinite(t) and t > 0. for t in data['ms'])):
                raise ValueError('Invalid planning time')
            row[mode+'_pass'] = int(verdict(data, goal, drift))
            row[mode+'_breach'] = int(data['peak_mm'] > drift)
            for field in ('final_mm', 'peak_mm'):
                row[mode+'_'+field] = data[field]
            for i in range(5):
                row[f'{mode}_plan{i+1}_ms'] = data['ms'][i] if i < len(data['ms']) else None
        result.append(row)
    return result


def contrasts(output, mode):
    a, b = mode+'_pass', 'full_pass'
    wins = sum(r[b] > r[a] for r in output)
    losses = sum(r[b] < r[a] for r in output)
    n = wins+losses
    return wins, losses, min(1., sum(comb(n, k) for k in range(min(wins, losses)+1))*2./2**n)


def report(rows, goal, drift, out):
    output = evaluate(rows, goal, drift)
    print('V176 recorded motions, goal <=', goal, 'mm, neighbor drift <=', drift, 'mm')
    print('Full is V176. Changing limits only rescores the recorded motions.')
    for name in ('all', *SCENES):
        subset = [r for r in output if name == 'all' or name == r['split']]
        for m in MODES:
            times = [t for r in rows if name == 'all' or name == r['split'] for t in r[m]['ms']]
            print(name, m, sum(r[m+'_pass'] for r in subset), '/', len(subset), 'breaches',
                  sum(r[m+'_breach'] for r in subset), 'P95 %.2f ms'%percentile(times), len(times), 'calls')
    for k in MODES[:-1]:
        print('V176 gains, losses and two-sided McNemar p vs', k, *contrasts(output, k))
    angles = [r['rotation_deg'] for r in output if r['rotation_deg'] is not None]
    if angles:
        print('Open four-step SO(3)', len(angles), 'windows, mean %.3f deg'%(sum(angles)/len(angles)),
              'P95 %.3f deg'%percentile(angles), 'under 10', sum(a < 10 for a in angles))
    else:
        print('No complete four-step windows')
    totals = {k: sum(r[k] for r in rows) for k in FIELDS}
    print('Trials with path braking', totals['braked'],
          'retimed images', totals['retimed'], 'of', totals['extra'])
    print('Executed recovery commands, top-up', totals['topup'], 'side', totals['side'])
    print('Reordered decisions', totals['reranked'], 'surviving the approach check', totals['survived'])
    if out:
        with out.open('x', encoding='utf8', newline='') as stream:
            table = csv.DictWriter(stream, fieldnames=output[0])
            table.writeheader()
            table.writerows(output)


def package(rows):
    """The reproducible archive uses only Python's standard library at review time."""
    evaluate(rows)
    data = BytesIO()
    with ZipFile(data, 'w') as z:
        for name, content in [('__main__.py', Path(__file__).read_bytes().replace(b'\r\n', b'\n')),
                              ('results.json', json.dumps(rows, allow_nan=False, separators=(',', ':')).encode())]:
            info = ZipInfo(name)
            info.create_system = 3
            z.writestr(info, content, compress_type=ZIP_DEFLATED)
    return data.getvalue()


def build(root, dest):
    import numpy as np
    from object_lab.observations import digest
    from pose_lab.audit import read
    from regain_lab.effects import recoveries
    from repeat_lab.score import checkpoint

    src = read(root/'scores/sources.json')
    study = read(root/'scores/paired.json')['cases']
    meta = read(root/'scores/summary.json')['paired']
    targets = read(root/'rollout.json')['targets']
    forecasts = read(root/'uncertainty.json')['adaptive']['rows']
    angles = {(r['split'], r['case']): r['open_deg'] for r in forecasts}
    if (len(angles) != len(forecasts) or len(angles) != targets['four_step_windows']
            or (angles and abs(sum(angles.values())/len(angles)-targets['four_step_rotation_deg']) > 1.e-5)):
        raise ValueError('Inconsistent open-loop endpoints')
    rows = []
    for s in study:
        k, i = s['split'], s['case']
        row = dict(split=k, case=i, first=s['first'], probe=s['full']['probe'], rotation_deg=angles.pop((k, i), None))
        for mode in MODES:
            stem = root/'paired'/k/f'{mode}-{i:03d}'
            for ext in ('.npz', '.json'):
                path = stem.with_suffix(ext)
                if digest(path) != src[path.relative_to(root).as_posix()]:
                    raise ValueError('Altered raw input')
            log = read(stem.with_suffix('.json'))
            if (log['split'], log['case'], log['mode']) != (k, i, mode) or not log['shared_probe']:
                raise ValueError('Incorrect trial identity')
            with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
                if checkpoint(z, log) != row['probe'] or s[mode]['probe'] != row['probe']:
                    raise ValueError('Mismatched probe')
                xy = z['state'][:, :, :2].astype(float)
                final = float(1000.*np.linalg.norm(z['goal']-xy[-1, 0]))
                peak = float(1000.*np.linalg.norm(xy[:, 1:]-xy[0, 1:], axis=-1).max())
                if mode == 'full':
                    if (len(z['actions']) == 5) != (row['rotation_deg'] is not None):
                        raise ValueError('Unmatched four-step window')
                    events = [e for batch in log['events'] for e in batch]
                    steps = recoveries(log)
                    row.update(braked=bool(len(z.get('brake_path', []))), retimed=sum(e['retimed'] for e in events),
                               extra=sum(e['extra_frame'] for e in events),
                               topup=sum(d['topup']['executed'] for d in steps),
                               side=sum(d['side']['executed'] for d in steps),
                               reranked=sum(d['reranked'] for d in steps), survived=sum(d['survived'] for d in steps))
            calls = [p['planning_ms'] for p in log['plans']]
            if (calls != s[mode]['profile'] or abs(final-s[mode]['final_mm']) > 1.e-6
                    or abs(peak-s[mode]['peak_mm']) > 1.e-6):
                raise ValueError('Disagreement with paired trial')
            row[mode] = dict(final_mm=final, peak_mm=peak, ms=calls)
        rows.append(row)
    out = evaluate(rows)
    for mode in MODES:
        if (sum(r[mode+'_pass'] for r in out) != meta[mode]['successes']
                or sum(r[mode+'_breach'] for r in out) != meta[mode]['breaches']
                or abs(percentile(t for r in rows for t in r[mode]['ms'])-meta[mode]['p95_ms']) > 1.e-7):
            raise ValueError('Disagreement with official metrics')
    if angles:
        raise ValueError('Surplus endpoints')
    blob = package(rows)
    with dest.open('xb') as stream:
        stream.write(blob)
    print(digest(dest))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--build', type=Path)
    cli.add_argument('--output', type=Path, default=Path('examples/v176-review.zip'))
    cli.add_argument('--csv', type=Path)
    cli.add_argument('--goal-mm', type=float, default=10.)
    cli.add_argument('--drift-mm', type=float, default=20.)
    args = cli.parse_args()
    if args.build:
        build(args.build, args.output)
    else:
        with ZipFile(sys.argv[0]) as archive:
            report(json.loads(archive.read('results.json')), args.goal_mm, args.drift_mm, args.csv)
