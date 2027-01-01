"""Build or run the portable V168 comparison of joint servo requests, visual estimates and repeated decisions."""
import argparse
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import choice_review, evidence_review as earlier

SCENES = earlier.SCENES
base = earlier.base


CONTROLS = ('axes_forward_mm', 'axes_left_mm', 'rebuilt', 'rebuild_mm')
GUARD = ('shadow_brake', 'shadow_stop', 'shadow_drift_mm')
EPS = 1.e-6


def checked_frames(log):
    """Retain the exposure clock and the V168 estimator and control increments."""
    frames = earlier.checked_frames(log)
    for group, raw in zip(frames, log['events'], strict=True):
        for frame, event in zip(group, raw, strict=True):
            frame.update({k:event[k] for k in CONTROLS+GUARD})
    corrections(frames)
    return frames


def corrections(frames):
    """Report requested incremental motion. Motion after rate limiting may differ."""
    moved = rebuilt = both = poses = guarded = 0
    peaks = []
    for group in frames:
        count = 0
        latched = False
        for frame in group:
            forward, left, n, mm = (frame[k] for k in CONTROLS)
            if (type(n) is not int or not 0 <= n <= 3
                    or any(type(v) not in (float, int) or not isfinite(v) for v in (forward, left, mm))
                    or mm < 0. or (n == 0 and mm > EPS)):
                raise ValueError('Invalid compensation or reconstruction')
            alarm, brake, drift = (frame[k] for k in GUARD)
            if (type(alarm) is not bool or type(brake) is not bool or type(drift) not in (int, float)
                    or not isfinite(drift) or drift < 0. or (not n and (alarm or drift > EPS))
                    or (alarm or latched) != brake):
                raise ValueError('Invalid reconstruction guard')
            latched = brake
            if n:
                rebuilt += 1
                poses += n
                peaks.append(mm)
            count += int(max(abs(forward), abs(left)) > EPS)
            both += int(min(abs(forward), abs(left)) > EPS)
        moved += int(count > 0)
        guarded += int(latched)
    return dict(compensated_pushes=moved, joint_axis_frames=both, reconstructed_frames=rebuilt,
                guarded_pushes=guarded, reconstructed_poses=poses, max_rebuild_mm=max(peaks, default=None))


def same(a, b):
    return all(abs(i-j) <= 1.e-7 for i, j in zip(a, b, strict=True))


def repeats(case, radius, limit):
    """Audit local replay outcomes independently from the primary V148 comparison."""
    record = case['decision3']
    ranked = earlier.rank(record)
    expected = ranked and ranked['reranked'] and record['selected'] == record['proposed']
    trials = case['replays']
    if (len(trials) != (2 if expected else 0)
            or any((r['split'], r['case'], r['repeat']) != (case['split'], case['case'], j)
                   for j, r in enumerate(trials))
            or trials and (not trials[0]['prefix'] or trials[0]['prefix'] != trials[1]['prefix'])):
        raise ValueError('Missing or mismatched repeat')
    result = [None, None]
    for j, pair in enumerate(trials):
        outcomes = {}
        for arm, option in (('full', 'after'), ('norl', 'before')):
            entry = pair[arm]
            final, peak = entry['final_mm'], entry['peak_mm']
            if (type(entry['kept']) is not bool
                    or not all(type(v) in (float, int) and isfinite(v) and v >= 0. for v in (final, peak))
                    or entry['success'] is not (final <= 10. and peak <= 20.)):
                raise ValueError('Inconsistent replay outcome')
            if entry['kept'] and (entry['action'] is None or
                                  not same(entry['action'], ranked[option]['action'])):
                raise ValueError('Assigned command differs from executed action')
            outcomes[arm] = int(final <= radius and peak <= limit)
        a, b = pair['full'], pair['norl']
        changed = a['kept'] and b['kept'] and not same(a['action'], b['action'])
        if changed is not pair['changed']:
            raise ValueError('Incorrect action contrast')
        if changed:
            result[j] = outcomes['full']-outcomes['norl']
    return dict(repeated_start=bool(trials), confirmed_twice=None not in result,
                replay_1_delta=result[0], replay_2_delta=result[1],
                stable_win=result == [1,1], stable_loss=result == [-1,-1])


def recount(cases, radius=10., limit=20.):
    rows = earlier.recount(cases, radius, limit)
    for row, case in zip(rows, cases, strict=True):
        row.update(corrections(case['frames']))
        row.update(repeats(case, radius, limit))
    return rows


def summary(cases, rows, scene=None):
    values = earlier.summary(cases, rows, scene)
    group = [r for r in rows if scene is None or r['split'] == scene]
    for field in ('compensated_pushes', 'guarded_pushes', 'joint_axis_frames', 'reconstructed_frames', 'reconstructed_poses',
                  'repeated_start', 'confirmed_twice', 'stable_win', 'stable_loss'):
        values[field] = sum(r[field] for r in group)
    return values


def build(root, dest):
    """Package the portable primary comparison together with all eligible repeats."""
    with TemporaryDirectory() as folder:
        table = Path(folder)/'measurements.zip'
        with redirect_stdout(StringIO()):
            earlier.build(root, table)
        with ZipFile(table) as archive:
            cases = json.loads(archive.read('results.json'))
            files = {name:archive.read(name) for name in archive.namelist() if name.startswith('tools/')}
            files['tools/evidence_review.py'] = archive.read('__main__.py')
    report = json.loads((root/'scores/impact.json').read_text(encoding='utf8'))
    grouped = {}
    for r in report['rows']:
        grouped.setdefault((r['split'],r['case']), []).append(r)
    for case in cases:
        stem = root/'paired'/case['split']/f"full-{case['case']:03d}"
        log = json.loads(stem.with_suffix('.json').read_text(encoding='utf8'))
        case['frames'] = checked_frames(log)
        trials = grouped.pop((case['split'],case['case']), [])
        case['replays'] = sorted(trials, key=lambda r:r['repeat'])
    rows = recount(cases)
    stats = summary(cases, rows)
    if (grouped or report['counts']['distinct_starts'] != stats['confirmed_twice']
            or report['counts']['stable_wins'] != stats['stable_win']):
        raise ValueError('Local replay counts differ from audit')
    for scene in SCENES:
        summary(cases, rows, scene)
    files['results.json'] = json.dumps(cases, allow_nan=False, separators=(',', ':')).encode()
    files['__main__.py'] = Path(__file__).read_bytes().replace(b'\r\n', b'\n')
    with ZipFile(dest, 'x') as archive:
        for name, buf in files.items():
            archive.writestr(ZipInfo(name), buf, compress_type=ZIP_DEFLATED)
    print(sha256(dest.read_bytes()).hexdigest())


def show(group, values):
    choice_review.show(group, values)
    print('Paired outcomes, exact two-sided McNemar p', format(values['mcnemar_p'], '.5g'))
    print('V168 requests', values['refresh_requests'], 'pushes with extra images',
          values['refreshed_pushes'], 'extra frames', values['extra_frames'], 'of', values['servo_frames'])
    print('V168 compensated pushes', values['compensated_pushes'],
          'frames with two correction axes', values['joint_axis_frames'],
          'poses reconstructed', values['reconstructed_poses'], 'over', values['reconstructed_frames'], 'frames',
          'pushes with a latched drift guard', values['guarded_pushes'])
    print('Matched V168 versus return ablation, starts', values['repeated_start'],
          'distinct commands twice', values['confirmed_twice'],
          'wins twice', values['stable_win'], 'losses twice', values['stable_loss'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build', type=Path, metavar='CAPTURES')
    cli.add_argument('--csv', type=Path)
    cli.add_argument('--goal-mm', type=float, default=10.)
    cli.add_argument('--drift-mm', type=float, default=20.)
    args = cli.parse_args()
    if args.build:
        build(args.build, Path('examples/v168-review.zip'))
        return
    with ZipFile(sys.argv[0]) as archive:
        cases = json.loads(archive.read('results.json'))
    rows = recount(cases, args.goal_mm, args.drift_mm)
    print('V148 versus experimental V168 (full) on recorded motions')
    print('Goal and peak neighbor displacement limits in mm', args.goal_mm, args.drift_mm)
    show('Overall', summary(cases, rows))
    print('Full pushes with interventions', *(k+'='+str(sum(r[k] for r in rows))
          for k in rows[0] if k.endswith('_pushes')))
    print('Full proposal changes', *(k+'='+str(sum(r[k] for r in rows)) for k in ('rl_changed', 'risk_changed')))
    print('Two-axis policy at exposures', *(k+'='+str(sum(r[k] for r in rows))
          for k in ('joint_updates', 'damped_updates', 'guard_updates', 'within_push_switches')))
    print('Repeated pairs compare V168 to the same controller with the learned return removed.')
    print('Each local delta equals the V168 pass flag minus the control pass flag. Missing means unconfirmed.')
    print('The local comparison changes only the value fee. The paired trials compare complete controllers.')
    print('Contact risk uses the original 20 mm drift limit, even when changing review thresholds.')
    for scene in SCENES:
        show(scene.title(), summary(cases, rows, scene))
    if args.csv:
        with args.csv.open('x', newline='', encoding='utf8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
