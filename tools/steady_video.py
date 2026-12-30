"""V156. Compare recorded camera exposures, reconstructed motion and controller requests."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from tools.belief_video import EPS, FIELDS, KINDS, excess, pair, turns
from object_lab.observations import digest
from pose_lab.audit import read
from tools.brake_video import brake_clock
from tools.descent_video import HZ, camera, check
from tools.repeat_video import (
    BLUE, GOLD, GREEN, MINT, PINK, RED, SIZE, WEB,
    bounds, clock, current_push, dot, encode, label, outcome, overhead,
    stage, status, timeline, trajectory, verify as verify_media,
)

WHITE, BG, NAVY = '#ffffff', '#e8eff4', '#10263d'
INK, SUB, EDGE = '#0f253b', '#435870', '#cedce5'
TEAL, ALERT, INDIGO = '#006a61', '#ad2d38', '#36409d'


def protocol():
    from steady_lab import robot
    return robot


def collect(root):
    """Scan all paired trials. Reject missing recordings and incomplete event logs."""
    robot = protocol()
    modes, splits, _ = robot.protocol('paired')
    if tuple(modes) != ('v148', 'full'):
        raise ValueError('Expected V148 and V156')
    rows = []
    for split in robot.FAMILIES:
        seed, count = splits[split][:2]
        folder = root/'paired'/split
        if (folder/'complete.txt').read_text().strip() != 'OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete split')
        meta = read(folder/'manifest.json')
        if (meta['split'], meta['block'], set(meta['modes']), meta['seed']) != (split, 'paired', set(modes), seed):
            raise ValueError('Unexpected protocol')
        for case in range(count):
            row = dict(split=split, case=case)
            for mode in modes:
                stem = folder/f'{mode}-{case:03d}'
                log = read(stem.with_suffix('.json'))
                if (log['split'], log['mode'], log['case']) != (split, mode, case) or not log['shared_probe']:
                    raise ValueError('Wrong recording')
                with np.load(stem.with_suffix('.npz'), allow_pickle=False) as f:
                    z = {k:f[k] for k in ('state', 'phase', 'goal', 'hz', 'ticks', 'servo_ticks')}
                if not np.array_equal(z['ticks'], log['ticks']) or not np.isfinite(z['goal']).all():
                    raise ValueError('Invalid goal or action clock')
                row[mode] = outcome(z)
                if mode == 'full':
                    curve = turns(z)
                    row['events'] = []
                    for push, group in enumerate(brake_clock(z, log['events']), 1):
                        for e in group:
                            tick = e['global_tick']
                            sample = {k:e[k] for k in FIELDS}
                            if not all((v is None and k.startswith('predicted_')) or
                                       (type(v) in (int, float) and np.isfinite(v)) for k, v in sample.items()):
                                raise ValueError('Nonfinite intervention')
                            row['events'].append(dict(sample, tick=tick, push=push, peak_turn_deg=float(curve[tick])))
                    # A controller can stop after the probe without issuing another push.
                    start = int(z['ticks'][-2])
                    t = start+int(np.flatnonzero(z['phase'][start:] == 2)[0])
                    row['fallback'] = dict(push=len(z['ticks'])-1, tick=t, peak_turn_deg=float(curve[t]))
            rows.append(row)
    return rows


def select(rows):
    """Pick recorded exposures. Label fallbacks when there is no such intervention or flip."""
    def high(e):
        return e[0]['split'] == 'high' and e[1]['push'] in (2, 3)

    def change(r):
        return int(r['full']['success'])-int(r['v148']['success'])

    def choose(key, r, e, title, reason):
        choices[key] = dict(split=r['split'], case=r['case'], v148=r['v148'], full=r['full'],
                            title=title, selection=reason, limit_ratio_drop=excess(r),
                            outcome_change={1:'gain', 0:'unchanged', -1:'loss'}[change(r)], **e)

    choices = {}
    events = [(r, e) for r in rows for e in r['events']]
    if not events:
        raise ValueError('No recorded RGB-D feedback')
    def both(e):
        return min(abs(e['joint_forward_mm']), abs(e['joint_left_mm'])) > EPS
    active = [(r, e) for r, e in events if max(abs(e['joint_forward_mm']), abs(e['joint_left_mm'])) > EPS]
    if active:
        row, event = max(active, key=lambda v:(both(v[1]), high(v), v[1]['joint_gain_mm'], v[1]['peak_turn_deg']))
        choose('joint', row, event, 'Steering and extending the same push' if both(event) else 'A single-axis adjustment',
               'both_axes' if both(event) else 'single_axis')
    else:
        row, event = max(events, key=lambda v:(high(v), v[1]['vision_shift_mm']))
        choose('joint', row, event, 'No additional steering or travel requested', 'unchanged_request')
    shifted = [(r, e) for r, e in events if e['vision_shift_mm'] > EPS]
    row, event = max(shifted or events, key=lambda v:(v[1]['peak_turn_deg'] >= 30., high(v), v[1]['vision_shift_mm']))
    choose('vision', row, event, 'How much does the RGB-D estimate move?',
           'no_shift' if not shifted else 'shift_after_turn' if event['peak_turn_deg'] >= 30. else 'measured_shift')

    for key, sign in [('gain', 1), ('loss', -1)]:
        flips = [r for r in rows if change(r) == sign]
        # In particular, prefer an actual failure to a lost margin between two passes.
        stable = [r for r in rows if not change(r) and r['full']['success'] == (sign == 1)]
        row = max(flips or stable or rows, key=lambda r:sign*excess(r))
        e = max(row['events'], key=lambda q:(q['push'], q['joint_gain_mm'], q['vision_shift_mm']),
                default=row.get('fallback'))
        title = 'Only V156 passed' if sign == 1 else 'Where V156 lost a pass'
        if not flips:
            title = 'No paired '+key+'   /   Compare the measured margins'
        choose(key, row, e, title, 'paired_'+key if flips else 'margin_comparison')
    return choices


def header(d, title, tag):
    d.rectangle((0, 0, 1920, 123), fill=NAVY)
    for j, c in enumerate((BLUE, GOLD, MINT)):
        x = 51+17*j
        d.rounded_rectangle((x, 49-7*j, x+10, 55), 2, fill=c)
    label(d, 117, 39, 'PHYSICAL AI SIMULATION LAB     /     FRANKA IN ISAAC SIM', 19, '#bbccdd', 1)
    label(d, 1870, 39, 'V156    /    CONTACT CONTROL', 20, MINT, 2, 'rm')
    label(d, 48, 87, title, 41, WHITE, 1)
    label(d, 1870, 88, tag, 26, WHITE, 2, 'rm')


def panel(image, item, x, tick, scene, scale, name, accent):
    z = item['z']
    now = min(tick, len(z['phase']))
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((x, 148, x+895, 681), 18, fill=WHITE)
    d.rounded_rectangle((x+25, 165, x+132, 206), 9, fill=accent)
    label(d, x+79, 185, name, 23, WHITE, 1, 'mm')
    label(d, x+155, 185, 'Reference' if name == 'V148' else 'Experimental', 23, SUB, 1)
    label(d, x+870, 185, status(item, now), 23, INK, 1, 'rm')
    rgb, stamp, kind, _ = camera(z, now)
    image.paste(Image.fromarray(rgb).resize((368, 207), Image.Resampling.LANCZOS), (x+25, 227))
    caption = 'Object pixels' if kind == 'Visual feedback' else 'Overhead RGB'
    if kind == 'Visual feedback' and not rgb.any():
        caption = 'No object pixels'
    label(d, x+25, 459, caption, 20, INK, 1)
    label(d, x+393, 459, f'{stamp/HZ:.3f} s', 20, SUB, 2, 'rm')
    d.rounded_rectangle((x+25, 484, x+393, 549), 9, fill=NAVY)
    for i, (tag, color) in enumerate((('Target', GOLD), ('Tool', BLUE), ('Neighbors', RED), ('Goal', WHITE))):
        dx, dy = x+45+192*(i%2), 503+27*(i//2)
        dot(d, (dx, dy), 7, color, 2 if tag == 'Goal' else 0)
        if tag == 'Neighbors':
            dot(d, (dx+17, dy), 7, GREEN)
        label(d, dx+(34 if tag == 'Neighbors' else 16), dy, tag, 18, WHITE)
    image.paste(overhead(item, now, scene, scale).resize((460, 292), Image.Resampling.LANCZOS), (x+410, 227))
    label(d, x+640, 541, 'Top view from recorded 3D poses', 19, SUB, 1, 'mm')
    d.line((x+25, 570, x+870, 570), fill=EDGE, width=2)
    error, peak = (v[now] for v in item['curves'])
    angle = item['turns'][now]
    metrics = (('Goal error   /   10 mm', f'{error:.2f} mm', INK if error > 10. else TEAL),
               ('Peak drift   /   20 mm', f'{peak:.2f} mm', ALERT if peak > 20. else TEAL),
               ('Peak turn this push', f'{angle:.1f}°', INK))
    for i, (text, value, color) in enumerate(metrics):
        dx = x+25+298*i
        label(d, dx, 598, text, 20, SUB, 1)
        label(d, dx, 640, value, 34, color, 2)


def traces(d, a, now):
    """Expose signed control requests and visible-pose movement on the measured clock."""
    z = a['z']
    k = current_push(z, now)
    lo, hi = map(int, z['ticks'][k:k+2])
    start = lo+int(np.flatnonzero(z['phase'][lo:hi] == 2)[0])
    end = int(z['actions'][k, 4]*HZ)
    samples = [e for e in a['rows'][k] if e['global_tick'] <= now]
    # The lift segment spans all measured feedback ticks after forward travel.
    span = max(end+39, max((e['tick'] for e in samples), default=0))
    d.rounded_rectangle((50, 706, 1870, 1013), 17, fill=NAVY)
    label(d, 75, 744, f'V156    /    Push {k+1}', 24, MINT, 1)
    label(d, 421, 744, 'Visual shift and additional paddle requests at each exposure', 23, WHITE, 1)
    label(d, 1845, 744, 'mm', 22, WHITE, 2, 'rm')
    xpos = lambda dt: 421+1000*dt/span
    d.rectangle((xpos(end), 782, xpos(span), 964), fill='#243d58')
    rows = (('vision_shift_mm', 'Max XY shift', GOLD, 34.), ('joint_forward_mm', 'Forward', MINT, 10.),
            ('joint_left_mm', 'Left (+)', PINK, 16.))
    for j, (field, name, color, factor) in enumerate(rows):
        y = 830+54*j
        label(d, 75, y-13, name, 22, color, 1)
        value = '—' if not samples else f'{samples[-1][field]:+.2f}'
        label(d, 381, y-13, value, 26, WHITE, 2, 'rm')
        d.line((xpos(0), y, xpos(span), y), fill='#435d78', width=2)
        for sample in samples:
            x, top = xpos(sample['tick']), y-factor*sample[field]
            d.line((x, y, x, top), fill=color, width=5)
            dot(d, (x, top), 5, color)
    cursor = xpos(min(span, max(0, now-start)))
    d.line((cursor, 782, cursor, 964), fill=WHITE, width=2)
    for i, name, anchor in ((0, 'Forward push', 'lm'), (end, 'Lift', 'mm'), (span, 'Release', 'rm')):
        label(d, xpos(i), 989, name, 18, '#bbccdd', 1, anchor)
    if not samples:
        label(d, 927, 855, 'Shared probe' if k == 0 else 'Waiting for an exposure', 21, '#bbccdd', 1, 'mm')
    d.line((1460, 782, 1460, 979), fill='#435d78', width=2)
    last = samples[-1] if samples else {}
    for n, (key, tag) in enumerate((('vision_sigma_mm', 'Position sigma'), ('vision_missing', 'Missing poses'),
                                    ('predicted_gap_mm', 'Predicted gap'), ('predicted_side_mm', 'Predicted left'))):
        value = last.get(key)
        text = '—' if value is None else f'{value} / 3' if key == 'vision_missing' else f'{value:.2f} mm'
        label(d, 1492, 801+51*n, tag, 20, '#bbccdd', 1)
        label(d, 1845, 801+51*n, text, 22, WHITE, 2, 'rm')


def comparison(items, scene, scale, key, entry, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, entry['title'], f"{entry['split'].title()} {entry['case']:03d}    /    {t/HZ:.3f} s")
    panel(image, items[0], 50, t, scene, scale, 'V148', INDIGO)
    panel(image, items[1], 975, t, scene, scale, 'V156', TEAL)
    traces(d, items[1], min(t, len(items[1]['z']['phase'])))
    focus = entry['tick']
    if t == focus:
        if key == 'joint':
            changes = []
            for field, positive, negative in (('joint_forward_mm', 'forward', 'back'),
                                               ('joint_left_mm', 'left', 'right')):
                value = entry[field]
                if abs(value) > EPS:
                    changes.append(f'{abs(value):.2f} mm {positive if value > 0 else negative}')
            msg = ('The controller requested '+ ' and '.join(changes)+'.'
                   if changes else 'The controller kept the inherited paddle request.')
        elif key == 'vision':
            msg = f"Maximum filtered XY shift was {entry['vision_shift_mm']:.3f} mm across the visible objects."
        else:
            a, b = entry['v148'], entry['full']
            msg = (f"Final goal error   {a['final_mm']:.2f} → {b['final_mm']:.2f} mm"
                   f"       Peak neighbor drift   {a['peak_mm']:.2f} → {b['peak_mm']:.2f} mm    (V148 → V156)")
        label(d, 50, 1047, f'Tick {t}    /    '+msg, 21, TEAL, 1)
        rate = 'PAUSED'
    else:
        label(d, 50, 1047, 'Last camera exposure   ·   Peak turn across three bodies   ·   Shorter trials hold the final pose', 20, SUB)
        rate = ('END' if t >= max(len(i['z']['phase']) for i in items)
                else '0.25×' if focus-96 <= t < focus+72 else '1×')
    label(d, 1870, 1047, f'240 Hz    /    {rate}', 20, INK, 2, 'rm')
    return image


def studio(items, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, 'The same controller across four scenes', f'V156    /    {t/HZ:.3f} s')
    for index, a in enumerate(items):
        x, y = 50+925*(index%2), 137+440*(index//2)
        z = a['z']
        now = min(t, len(z['phase']))
        j = int(np.searchsorted(z['studio_ticks'], now, side='right')-1)
        if j < 0:
            raise ValueError('Missing first studio exposure')
        d.rounded_rectangle((x, y, x+895, y+416), 17, fill=WHITE)
        with Image.open(a['paths'][j]) as src:
            if src.size != (960, 540):
                raise ValueError('Unexpected studio resolution')
            image.paste(src.convert('RGB').resize((664, 374), Image.Resampling.LANCZOS), (x+20, y+21))
        dx = x+704
        done = now >= len(z['phase'])
        passed = all(c[now] <= limit for c, limit in zip(a['curves'], (10., 20.)))
        text = ('Joint pass' if passed else 'Failed') if done else f'Push {current_push(z, now)+1}'
        if not done and now >= z['ticks'][-1]:
            text = 'Final check'
        label(d, dx, y+40, a['log']['split'].title()+' 000', 26, INK, 1)
        label(d, dx, y+81, text, 24, ALERT if text == 'Failed' else TEAL, 1)
        label(d, dx, y+115, stage(z, now), 18, SUB)
        for n, (curve, tag, limit) in enumerate(zip(a['curves'], ('Goal error', 'Peak drift'), (10., 20.))):
            pos = y+166+n*85
            label(d, dx, pos, tag, 19, SUB, 1)
            exceeded = curve[now] > limit and (n == 1 or done)
            label(d, dx, pos+35, f'{curve[now]:.2f} mm', 24, ALERT if exceeded else INK, 2)
        count = sum(e['global_tick'] <= now and e['joint_active'] for group in a['rows'] for e in group)
        label(d, dx, y+337, 'Paddle offsets', 19, SUB, 1)
        label(d, dx, y+372, str(count), 25, INDIGO if count else INK, 2)
    label(d, 50, 1041, 'Isaac Sim studio captures   ·   First trial per scene   ·   Shorter runs hold the final image', 20, SUB)
    label(d, 1870, 1041, 'Goal ≤ 10 mm     /     Peak drift ≤ 20 mm', 20, INK, 1, 'rm')
    return image


def build(root, selection, out=None, ffmpeg='ffmpeg'):
    robot = protocol()
    films = {}
    for key in KINDS:
        entry = films[key] = selection[key].copy()
        items = pair(root, entry)
        if any(outcome(a['z']) != entry[k] for a, k in zip(items, ('v148', 'full'), strict=True)):
            raise ValueError('Outcome changed between selection and encode')
        last = max(len(i['z']['phase']) for i in items)
        ticks, poster = timeline(last, entry['tick'])
        clock(entry, ticks, poster, 30, items)
        if out is not None:
            scene = robot.arm_layout(entry['split'])
            scale = bounds(items)
            encode(out, key, entry, ticks, lambda t:comparison(items, scene, scale, key, entry, t), ffmpeg)

    items = [trajectory(root, s, 0, 'full') for s in robot.FAMILIES]
    panels = [dict(split=s, case=0, **outcome(a['z'])) for s, a in zip(robot.FAMILIES, items)]
    entry = films['studio'] = dict(panels=panels)
    last = max(len(a['z']['phase']) for a in items)
    ticks = list(range(0, last, 16))+[last]*45
    midpoints = [np.mean(np.flatnonzero(a['z']['phase'][:int(a['z']['ticks'][1])] == 2)) for a in items]
    poster = int(np.argmin(np.abs(np.asarray(ticks)-np.median(midpoints))))
    clock(entry, ticks, poster, 15, items)
    if out is not None:
        for a, s in zip(items, robot.FAMILIES):
            paths = sorted((root/'paired'/s/'frames').glob('*.jpg'))
            if any(p.name != f'{i:05d}.jpg' for i, p in enumerate(paths)):
                raise ValueError('Studio frames out of order')
            check(a['log'], a['z'], paths)
            a['paths'] = paths
        encode(out, 'studio', entry, ticks, lambda t:studio(items, t), ffmpeg)
    return dict(films=films)


def verify(folder, report, ffmpeg, site=None):
    if site is not None:
        for key in report['films']:
            for ext in ('mp4', 'png'):
                if digest(site/f'v156-{key}.{ext}') != digest(folder/f'film-{key}.{ext}'):
                    raise ValueError('Site copy differs for '+key)
    verify_media(folder, report, ffmpeg)


def publish(out, root, site):
    copies = [(out/'film-index.json', root/'film-index.json')]
    for key in (*KINDS, 'studio'):
        for ext in ('png', 'mp4'):
            src = out/f'film-{key}.{ext}'
            copies.extend(((src, root/src.name), (src, site/f'v156-{key}.{ext}')))
    if any(dest.exists() for _, dest in copies):
        raise FileExistsError('Release files already exist')
    if not all(src.is_file() and dest.parent.is_dir() for src, dest in copies):
        raise FileNotFoundError('Missing film or release directory')
    for src, dest in copies:
        with src.open('rb') as source, dest.open('xb') as target:
            shutil.copyfileobj(source, target)


def main():
    robot = protocol()
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--ffmpeg', default='ffmpeg')
    p.add_argument('--out', type=Path, help='Encode in a fresh preview directory or verify an existing preview')
    options = p.add_mutually_exclusive_group()
    for mode in ('select', 'publish', 'verify'):
        options.add_argument('--'+mode, action='store_true')
    args = p.parse_args()
    root = args.root.resolve()
    if args.publish and (root != robot.ROOT or args.out):
        p.error('Publishing requires the project reference folder and no output override')
    if not (args.out or args.select or args.verify or args.publish):
        p.error('Choose a fresh --out directory')
    selected = select(collect(root))
    if args.select:
        print(json.dumps(selected, indent=2, allow_nan=False))
        return
    if args.verify:
        verify(args.out or root, build(root, selected), args.ffmpeg, WEB if root == robot.ROOT and not args.out else None)
        return
    if args.publish and (root/'film-index.json').exists():
        raise FileExistsError('Published films already exist')
    with TemporaryDirectory() as temp:
        out = args.out or Path(temp)
        if args.out:
            out.mkdir(parents=True, exist_ok=False)
        report = build(root, selected, out, args.ffmpeg)
        (out/'film-index.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n',
                                            encoding='utf8', newline='\n')
        verify(out, report, args.ffmpeg)
        if args.publish:
            publish(out, root, WEB)


if __name__ == '__main__':
    main()
