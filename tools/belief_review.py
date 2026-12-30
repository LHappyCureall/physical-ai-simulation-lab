"""Build or run the portable V152 review. Only the builder requires NumPy."""
import argparse
import csv
from hashlib import sha256
import json
from math import ceil, floor, hypot, isfinite
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


MODES = ('v148', 'full')
EFFECTS = {'early':'early_trim_mm', 'side':'lateral_mm', 'brake':'trim_mm', 'alarm':'early_alarm',
           'joint':'joint_gain_mm', 'vision':'vision_shift_mm'}
LAYOUTS = {(s, i) for s in ('low', 'high', 'west', 'east') for i in range(27)}


def p95(values):
    """Linear interpolation on the pooled planning calls."""
    v = sorted(values)
    pos = (len(v)-1)*.95
    return v[floor(pos)]+(pos-floor(pos))*(v[ceil(pos)]-v[floor(pos)])


def roster(rows):
    if len(rows) != len(LAYOUTS) or {(r['split'], r['case']) for r in rows} != LAYOUTS:
        raise ValueError('Expected exactly 27 cases per scene')
    if len({r['full']['probe'] for r in rows}) != len(rows):
        raise ValueError('Reused physical start')
    if any(r['first'] not in MODES or r['v148']['probe'] != r['full']['probe'] for r in rows):
        raise ValueError('Mismatched pair')


def review(rows, radius=10., limit=20.):
    """Rescore each fixed trajectory, including intermediate neighbor excursions."""
    if not all(isfinite(v) and v >= 0 for v in (radius, limit)):
        raise ValueError('Use finite, nonnegative tolerances')
    roster(rows)
    out = []
    for row in rows:
        line = {k:row[k] for k in ('split', 'case', 'first')}
        for key in MODES:
            a = row[key]
            residual, peaks, profile = a['residual_mm'], a['peak_mm'], a['profile']
            if (len(residual) != 2 or len(peaks) != 2 or not all(map(isfinite, residual))
                    or not all(isfinite(v) and v >= 0 for v in peaks)
                    or not 1 <= len(a['effects']) <= 5 or not profile
                    or not all(isfinite(t) and t > 0. for t in profile)):
                raise ValueError('Invalid geometry, timing or stroke count')
            final, peak = hypot(*residual), max(peaks)
            line.update({key+'_final_mm':final, key+'_peak_mm':peak,
                         key+'_pass':final <= radius and peak <= limit,
                         key+'_side_mm':a['side_mm'], key+'_probe_sha256':a['probe'],
                         key+'_calls':len(profile), key+'_strokes':len(a['effects'])})
        full = row['full']
        for field in EFFECTS:
            name = 'lateral' if field == 'side' else field
            line[name+'_pushes'] = sum(e[field] is not None for e in full['effects'])
        for name in ('rl_changed', 'risk_changed'):
            line[name] = sum(s[name] is True for s in full['searches'])
        angle = row['four_step_deg']
        if ((angle is not None) != (len(full['effects']) == 5)
                or angle is not None and not 0. <= angle <= 180.):
            raise ValueError('Four post-probe pushes required per rotation sample')
        line.update(four_step_deg=angle, above_30=None if angle is None else angle > 30.)
        out.append(line)
    return out


def tails(data):
    """One terminal angular error per eligible sequence, keyed independently of sort order."""
    angles = {}
    for row in data['rows']:
        key = row['split'], row['case']
        steps = row['errors_by_horizon']
        if (key not in LAYOUTS or key in angles or len(steps) != 4 or steps[-1] != row['error_deg']
                or not all(0. <= x <= 180. for x in steps)):
            raise ValueError('Invalid four-step record')
        angles[key] = steps[-1]
    if len(angles) != data['windows'] or sum(a > 30. for a in angles.values()) != data['above_30']:
        raise ValueError('Tail count mismatch')
    return angles


def check_events(events, ticks, effects):
    """Reconstruct each first intervention tick from the full servo event stream."""
    if len(events) != len(effects) or sum(map(len, events)) != len(ticks):
        raise ValueError('Bad servo clock')
    start = 0
    for group, effect in zip(events, effects):
        stamps = ticks[start:start+len(group)]
        for name, field in EFFECTS.items():
            first = next((int(t) for t, e in zip(stamps, group) if abs(e[field]) > 1.e-6), None)
            if first != effect[name]:
                raise ValueError('Inconsistent intervention onset')
        start += len(group)


def build(root, dest):
    import numpy as np
    cases = json.loads((root/'scores/paired.json').read_text(encoding='utf8'))['cases']
    roster(cases)
    angles = tails(json.loads((root/'scores/tails.json').read_text(encoding='utf8')))
    for c in cases:
        c['four_step_deg'] = angles.get((c['split'], c['case']))
        for key in MODES:
            stem = root/'paired'/c['split']/f"{key}-{c['case']:03d}"
            log = json.loads(stem.with_suffix('.json').read_text(encoding='utf8'))
            a = c[key]
            if ((log['split'], log['case'], log['mode']) != (c['split'], c['case'], key)
                    or [p['planning_ms'] for p in log['plans']] != a['profile']):
                raise ValueError('Wrong recording or call timings')
            with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
                xy = z['state'][:, :, :2].astype(float)
                residual = 1000.*(z['goal']-xy[-1, 0])
                peaks = 1000.*np.linalg.norm(xy[:, 1:]-xy[0, 1:], axis=-1).max(axis=0)
                if len(z['ticks']) != len(a['effects'])+1 or len(xy) != a['ticks']+1:
                    raise ValueError('Bad stroke or physics clock')
                if key == 'full':
                    check_events(log['events'], z['servo_ticks'], a['effects'])
            if (abs(np.linalg.norm(residual)-a['final_mm']) > 1.e-7
                    or abs(peaks.max()-a['peak_mm']) > 1.e-7):
                raise ValueError('Recorded geometry differs from score')
            # Keep the measurements and decision changes. Discard model internals.
            c[key] = {k:a[k] for k in ('probe', 'side_mm', 'profile', 'effects', 'success')}
            c[key].update(residual_mm=residual.tolist(), peak_mm=peaks.tolist())
            if key == 'full':
                c[key]['searches'] = [{k:s[k] for k in ('rl_changed', 'risk_changed')} for s in a['searches']]
    rows = review(cases)
    if any(r[k+'_pass'] != c[k]['success'] for c, r in zip(cases, rows) for k in MODES):
        raise ValueError('Threshold mismatch')
    payload = json.dumps(cases, allow_nan=False, separators=(',', ':')).encode()
    with ZipFile(dest, 'x') as archive:
        archive.writestr(ZipInfo('__main__.py'), Path(__file__).read_bytes().replace(b'\r\n', b'\n'),
                         compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo('results.json'), payload, compress_type=ZIP_DEFLATED)
    print(sha256(dest.read_bytes()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build', type=Path, metavar='CAPTURES')
    cli.add_argument('--csv', type=Path)
    cli.add_argument('--goal-mm', type=float, default=10.)
    cli.add_argument('--drift-mm', type=float, default=20.)
    args = cli.parse_args()
    if args.build:
        build(args.build, Path('examples/v152-review.zip'))
        return
    with ZipFile(sys.argv[0]) as archive:
        cases = json.loads(archive.read('results.json'))
    out = review(cases, args.goal_mm, args.drift_mm)
    print('Recorded motions with tolerances in mm', args.goal_mm, args.drift_mm)
    for key in MODES:
        latencies = [t for c in cases for t in c[key]['profile']]
        print(key, 'passes', sum(r[key+'_pass'] for r in out), 'of', len(out),
              'P95', round(p95(latencies), 2), 'ms over', len(latencies), 'calls')
    print('Gained', sum(r['full_pass'] and not r['v148_pass'] for r in out),
          'lost', sum(r['v148_pass'] and not r['full_pass'] for r in out))
    print('Full pushes with interventions', *(k+'='+str(sum(r[k] for r in out))
          for k in out[0] if k.endswith('_pushes')))
    print('Full proposal changes', *(k+'='+str(sum(r[k] for r in out)) for k in ('rl_changed', 'risk_changed')))
    errors = [r['four_step_deg'] for r in out if r['four_step_deg'] is not None]
    print('Full four-step rotation over', len(errors), 'windows, mean',
          round(mean(errors), 3) if errors else 'n/a', 'deg, above 30 deg', sum(v > 30. for v in errors))
    if args.csv:
        with args.csv.open('x', newline='', encoding='utf8') as file:
            writer = csv.DictWriter(file, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)


if __name__ == '__main__':
    main()
