"""Build or run the portable V164 Franka comparison, including the adaptive camera clock."""
import argparse
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from math import comb, isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import choice_review as earlier

SCENES = earlier.SCENES
base = earlier.base
EXPERTS = earlier.EXPERTS


def exact_p(gains, losses):
    """Two-sided exact McNemar test on discordant layouts only."""
    n = gains+losses
    return min(1., 2*sum(comb(n, k) for k in range(min(gains, losses)+1))/(1 << n))


def risk_fields(record, log):
    """Attach active branch predictions to a reviewed shortlist, never fill missing risk with zero."""
    if record is None:
        return None
    rows = log['plans'][2]['descent128']['rows']
    multiple = sum(bool(r and r['rl']['target']) for r in rows) >= 2
    for item in record['options']:
        rl = rows[item['index']]['rl']
        item['contact_risk'] = rl['branch']['contact_risk'] if multiple and rl['target'] else None
    return record


def extract(log, actions):
    return risk_fields(earlier.extract(log, actions), log)


def rank(record):
    """Rebuild the value-fee comparison on exactly the same unblocked shortlist."""
    if record:
        for item in record['options']:
            p = item['contact_risk']
            if p is not None and (type(p) not in (int, float) or not 0. <= p <= 1.):
                raise ValueError('Invalid contact risk')
    return earlier.rank(record)


def checked_frames(log):
    """Match the new exposures to the issued command and the original 240 Hz clock."""
    fields = ('tick', 'refresh_requested', 'extra_frame', 'vision_shift_mm')
    frames = [[{k:e[k] for k in fields} for e in group] for group in log['events']]
    refresh_counts(frames)
    for k, (group, cmd) in enumerate(zip(frames, log['actions'], strict=True)):
        if not group:
            continue
        d = log['plans'][k]['descent128']
        selected = d['rows'][d['selected']]
        score = selected['refresh_score']
        if (selected['refresh_requested'] is not group[0]['refresh_requested']
                or type(score) not in (int, float) or not 0. <= score <= 1.):
            raise ValueError('Refresh differs from issued plan')
        normal = [e['tick'] for e in group if not e['extra_frame']]
        extra = [e['tick'] for e in group if e['extra_frame']]
        # The inherited camera starts at tick 48 and runs at 15 or 30 Hz.
        end = round(240*(cmd[4]+.16))
        if not any(normal == list(range(48, end, step)) for step in (8, 16)):
            raise ValueError('Invalid nominal camera clock')
        expected = [(a+b)//2 for a, b in zip(normal, normal[1:])
                    if selected['refresh_requested'] and b-a >= 8 and .30*240*cmd[4] <= a < 240*(cmd[4]+.08)]
        if extra != expected:
            raise ValueError('Extra exposures differ from scheduled midpoints')
    return frames


def refresh_counts(groups):
    """Count extra captures separately from requests, even on strokes with no extra images."""
    requests = refreshed = exposures = added = 0
    largest = None
    for group in groups:
        if not group:
            continue
        request = group[0]['refresh_requested']
        previous = -1
        extra = 0
        for e in group:
            shift = e['vision_shift_mm']
            if (type(request) is not bool or e['refresh_requested'] is not request
                    or type(e['extra_frame']) is not bool or (e['extra_frame'] and not request)
                    or type(e['tick']) is not int or e['tick'] <= previous
                    or type(shift) not in (int, float) or not isfinite(shift) or shift < 0.):
                raise ValueError('Inconsistent visual refresh log')
            previous = e['tick']
            if e['extra_frame']:
                extra += 1
                largest = shift if largest is None else max(largest, shift)
        requests += int(request)
        exposures += len(group)
        added += extra
        refreshed += int(extra > 0)
    return dict(refresh_requests=requests, refreshed_pushes=refreshed, extra_frames=added,
                servo_frames=exposures, extra_max_shift_mm=largest)


def recount(cases, radius=10., limit=20.):
    rows = earlier.recount(cases, radius, limit)
    for row, case in zip(rows, cases, strict=True):
        frames = case['frames']
        if list(map(len, frames)) != list(map(len, case['experts'])):
            raise ValueError('Incomplete visual refresh stream')
        row.update(refresh_counts(frames))
        decision = rank(case['decision3'])
        for k in ('before', 'after'):
            row[f'push3_{k}_risk'] = decision[k]['contact_risk'] if decision else None
    return rows


def summary(cases, rows, scene=None):
    values = earlier.summary(cases, rows, scene)
    group = [r for r in rows if scene is None or r['split'] == scene]
    values['mcnemar_p'] = exact_p(values['gained'], values['lost'])
    for k in ('refresh_requests', 'refreshed_pushes', 'extra_frames', 'servo_frames'):
        values[k] = sum(r[k] for r in group)
    return values


def build(root, dest):
    """Verify the measurements against the full records before packing a small archive."""
    with TemporaryDirectory() as folder:
        table = Path(folder)/'measurements.zip'
        with redirect_stdout(StringIO()):
            earlier.build(root, table)
        with ZipFile(table) as archive:
            cases = json.loads(archive.read('results.json'))
            files = {name:archive.read(name) for name in ('tools/__init__.py', 'tools/steady_review.py',
                                                          'tools/belief_review.py')}
            files['tools/choice_review.py'] = archive.read('__main__.py')
    for case in cases:
        stem = root/'paired'/case['split']/f"full-{case['case']:03d}"
        log = json.loads(stem.with_suffix('.json').read_text(encoding='utf8'))
        case['frames'] = checked_frames(log)
        risk_fields(case['decision3'], log)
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
    print('Paired outcomes, exact two-sided McNemar p', format(values['mcnemar_p'], '.5g'))
    print('V164 pushes requesting refresh', values['refresh_requests'], 'with extra images',
          values['refreshed_pushes'], 'extra frames', values['extra_frames'], 'of', values['servo_frames'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--build', type=Path, metavar='CAPTURES')
    cli.add_argument('--csv', type=Path)
    cli.add_argument('--goal-mm', type=float, default=10.)
    cli.add_argument('--drift-mm', type=float, default=20.)
    args = cli.parse_args()
    if args.build:
        build(args.build, Path('examples/v164-review.zip'))
        return
    with ZipFile(sys.argv[0]) as archive:
        cases = json.loads(archive.read('results.json'))
    rows = recount(cases, args.goal_mm, args.drift_mm)
    print('V148 versus experimental V164 (full) on recorded motions')
    print('Goal and peak neighbor displacement limits in mm', args.goal_mm, args.drift_mm)
    show('Overall', summary(cases, rows))
    print('Full pushes with interventions', *(k+'='+str(sum(r[k] for r in rows))
          for k in rows[0] if k.endswith('_pushes')))
    print('Full proposal changes', *(k+'='+str(sum(r[k] for r in rows)) for k in ('rl_changed', 'risk_changed')))
    print('Two-axis policy at exposures', *(k+'='+str(sum(r[k] for r in rows))
          for k in ('joint_updates', 'damped_updates', 'guard_updates', 'within_push_switches')))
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
