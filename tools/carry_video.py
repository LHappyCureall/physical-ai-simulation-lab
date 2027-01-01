"""V168. Compare measured Franka trials, joint paddle compensation and visual reconstruction."""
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
from tools.evidence_review import EXPERTS
from tools.carry_review import CONTROLS, GUARD, checked_frames
from tools.steady_video import panel, ALERT, BG, INDIGO, INK, NAVY, SUB, TEAL, WHITE
from tools.descent_video import HZ, check
from tools.repeat_video import (
    BLUE, GOLD, MINT, PINK, SIZE, WEB,
    bounds, clock, current_push, dot, encode, label, outcome,
    stage, timeline, trajectory, verify as verify_media,
)


def protocol():
    from carry_lab import robot
    return robot


def collect(root):
    """Scan all paired trials. Reject missing recordings and incomplete event logs."""
    robot = protocol()
    modes, splits, _ = robot.protocol('paired')
    if tuple(modes) != ('v148', 'full') or len(robot.FAMILIES) != 4:
        raise ValueError('Expected V148 and V168 in four scenes')
    rows = []
    for split in robot.FAMILIES:
        seed, count = splits[split][:2]
        folder = root/'paired'/split
        if (folder/'complete.txt').read_text().strip() != 'OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete split')
        meta = read(folder/'manifest.json')
        roster = [f'{m}-{i:03d}' for i in range(count) for m in robot.order(modes, split, i)]
        if (count != 27 or meta['recordings'] != roster
                or (meta['split'], meta['block'], tuple(meta['modes']), meta['seed']) != (split, 'paired', modes, seed)):
            raise ValueError('Unexpected protocol')
        for case in range(count):
            row = dict(split=split, case=case)
            for mode in modes:
                stem = folder/f'{mode}-{case:03d}'
                log = read(stem.with_suffix('.json'))
                if (log['split'], log['mode'], log['case']) != (split, mode, case) or not log['shared_probe']:
                    raise ValueError('Wrong recording')
                with np.load(stem.with_suffix('.npz'), allow_pickle=False) as f:
                    z = {k:f[k] for k in ('state', 'phase', 'goal', 'hz', 'ticks', 'servo_ticks', 'actions')}
                if not np.array_equal(z['ticks'], log['ticks']) or not np.isfinite(z['goal']).all():
                    raise ValueError('Invalid goal or action clock')
                row[mode] = outcome(z)
                if mode == 'v148':
                    goal = z['goal']
                    probe = z['state'][:int(z['ticks'][1])+1]
                else:
                    if not np.array_equal(goal, z['goal']) or not np.array_equal(probe, z['state'][:int(z['ticks'][1])+1]):
                        raise ValueError('Pair does not share a recorded probe and goal')
                    curve = turns(z)
                    if not np.array_equal(z['actions'], log['actions']):
                        raise ValueError('Log differs from the recorded commands')
                    row['events'] = []
                    checked_frames(log)
                    for push, group in enumerate(brake_clock(z, log['events']), 1):
                        if not group:
                            continue
                        d = log['plans'][push-1]['descent128']
                        selected = d['rows'][d['selected']]
                        score = selected['refresh_score']
                        extra, previous = 0, None
                        for e in group:
                            tick = e['global_tick']
                            sample = {k:e[k] for k in FIELDS + CONTROLS}
                            if not all((v is None and k.startswith('predicted_')) or
                                       (type(v) in (int, float) and np.isfinite(v)) for k, v in sample.items()):
                                raise ValueError('Nonfinite intervention')
                            if e['expert'] not in EXPERTS:
                                raise ValueError('Unrecognized feedback policy')
                            sample.update({k:e[k] for k in ('axes_gain_mm','axes_error_forward_mm',
                                                             'axes_error_left_mm')+GUARD})
                            sample.update({k:selected[k] for k in ('memory_risk','memory_support',
                                                                    'memory_shift_deg')})
                            if not all(v is None or np.isfinite(v) for v in sample.values()):
                                raise ValueError('Nonfinite estimator or control output')
                            extra += int(e['extra_frame'])
                            row['events'].append(dict(sample, tick=tick, push=push, extra_count=extra,
                                                      refresh_score=score, extra_frame=e['extra_frame'],
                                                      refresh_requested=e['refresh_requested'],
                                                      expert=e['expert'], previous_expert=previous,
                                                      peak_turn_deg=float(curve[tick])))
                            previous = e['expert']
                    # A controller can stop after the probe without issuing another push.
                    start = int(z['ticks'][-2])
                    t = start+int(np.flatnonzero(z['phase'][start:] == 2)[0])
                    row['fallback'] = dict(push=len(z['ticks'])-1, tick=t, peak_turn_deg=float(curve[t]))
            rows.append(row)
    return rows


def select(rows):
    """Prioritize measured V166 increments and actual reconstructions, not triggers."""
    def change(r):
        return int(r['full']['success'])-int(r['v148']['success'])

    def choose(key, r, e, title, reason):
        choices[key] = dict(split=r['split'], case=r['case'], v148=r['v148'], full=r['full'],
                            title=title, selection=reason, limit_ratio_drop=excess(r),
                            outcome_change={1:'gain', 0:'unchanged', -1:'loss'}[change(r)], **e)

    def unused(row):
        return all((row['split'],row['case']) != (r['split'],r['case']) for r in choices.values())

    def axes(e):
        return abs(e['axes_forward_mm']), abs(e['axes_left_mm'])

    choices = {}
    events = [(r,e) for r in rows for e in r['events']]
    if not events:
        raise ValueError('No recorded RGB-D feedback')
    increments = [(r,e) for r,e in events if max(axes(e)) > EPS]
    if increments:
        row, event = max(increments, key=lambda v:(min(axes(v[1])) > EPS, min(axes(v[1])), max(axes(v[1]))))
        if min(axes(event)) > EPS:
            choose('joint', row, event, 'How Franka adjusts a push along two axes', 'both_axes')
        else:
            choose('joint', row, event, 'Adjusting a single axis during a push', 'single_axis')
    else:
        row, event = max(events, key=lambda v:v[1]['peak_turn_deg'])
        choose('joint', row, event, 'No additional compensation was issued', 'no_increment')

    occluded = [(r,e) for r,e in events if e['rebuilt']]
    if occluded:
        row, event = max(occluded, key=lambda v:(v[1]['shadow_brake'], v[1]['peak_turn_deg'] >= 30.,
                                                  unused(v[0]), v[1]['extra_frame'], v[1]['rebuild_mm']))
        if event['shadow_brake']:
            choose('vision', row, event, 'When an inferred pose triggers the drift guard', 'drift_guard')
        else:
            choose('vision', row, event, 'Tracking a hidden pose between observations', 'reconstruction')
    else:
        row, event = max(events, key=lambda v:(v[1]['extra_frame'], unused(v[0]), v[1]['vision_shift_mm']))
        choose('vision', row, event, 'No reconstructed poses   /   Camera updates', 'no_reconstruction')

    for key, sign in [('gain', 1), ('loss', -1)]:
        flips = [r for r in rows if change(r) == sign]
        stable = [r for r in rows if not change(r) and r['full']['success'] == (sign == 1)]
        row = max(flips or stable or rows, key=lambda r:(unused(r), sign*excess(r)))
        e = max(row['events'], key=lambda q:(q['push'], max(axes(q)), q['rebuild_mm']),
                default=row.get('fallback'))
        title = 'Only V168 passed' if sign == 1 else 'Where V168 lost a pass'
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
    label(d, 1870, 39, 'V168    /    CLOSED-LOOP CONTROL', 20, MINT, 2, 'rm')
    label(d, 48, 87, title, 41, WHITE, 1)
    label(d, 1870, 88, tag, 26, WHITE, 2, 'rm')


def vector(d, sample):
    """Local push coordinates. Show a request relative to the inherited control term."""
    cx, cy = 1660, 895
    label(d, cx, 801, 'Forward (+)', 18, MINT, 1, 'mm')
    label(d, cx, 988, 'Back', 18, '#bbccdd', 1, 'mm')
    label(d, 1491, cy, 'Left (+)', 18, PINK, 1)
    label(d, 1845, cy, 'Right', 18, '#bbccdd', 1, 'rm')
    d.ellipse((cx-73,cy-73,cx+73,cy+73), outline='#52718e', width=2)
    d.line((cx-84,cy,cx+84,cy), fill='#52718e', width=2)
    d.line((cx,cy-78,cx,cy+78), fill='#52718e', width=2)
    if sample:
        fw, left = sample['axes_forward_mm'], sample['axes_left_mm']
        length = np.hypot(fw, left)
        if length > EPS:
            # The circle encodes direction only. Report magnitude separately.
            u = np.array([-left, -fw])/length
            v = np.array([-u[1], u[0]])
            end = np.array([cx,cy])+73*u
            d.line((cx, cy, *end), fill=GOLD, width=5)
            d.polygon([tuple(end),tuple(end-14*u+8*v),tuple(end-14*u-8*v)], fill=GOLD)
        label(d, 1845, 978, f'{length:.3f} mm', 18, GOLD, 2, 'rm')
    dot(d, (cx, cy), 5, WHITE)


def traces(d, a, now, vision=False):
    """Use samples from this stroke up to the current physical tick only."""
    z = a['z']
    k = current_push(z, now)
    lo, hi = map(int, z['ticks'][k:k+2])
    start = lo+int(np.flatnonzero(z['phase'][lo:hi] == 2)[0])
    end = int(z['actions'][k, 4]*HZ)
    samples = [e for e in a['rows'][k] if e['global_tick'] <= now]
    span = max(end+39, max((e['tick'] for e in samples), default=0))
    d.rounded_rectangle((50, 706, 1870, 1013), 17, fill=NAVY)
    label(d, 75, 744, f'V168    /    Push {k+1}', 24, MINT, 1)
    dot(d, (431, 744), 7, BLUE)
    label(d, 450, 744, 'Extra RGB-D frame', 21, WHITE, 1)
    dot(d, (713, 744), 7, BLUE, 2)
    label(d, 732, 744, 'Regular frame', 21, WHITE, 1)
    if samples:
        mode = {'joint':'Joint', 'damped':'Damped', 'guard':'Guard'}[samples[-1]['expert']]
        label(d, 1420, 744, 'Feedback     /     '+mode, 22, MINT, 1, 'rm')
    label(d, 1660, 744, 'Visual reconstruction' if vision else 'Correction direction', 22, WHITE, 1, 'mm')
    last = samples[-1] if samples else {}
    xpos = lambda dt: 421+1000*dt/span
    d.rectangle((xpos(end), 782, xpos(span), 964), fill='#243d58')
    for sample in samples:
        dot(d, (xpos(sample['tick']), 787), 6, BLUE, 0 if sample['extra_frame'] else 2)
    if vision:
        rows = (('vision_shift_mm', 'Filter shift', GOLD, 32.), ('rebuilt', 'Inferred poses', MINT, 10.),
                ('rebuild_mm', 'Est. travel', PINK, 4.))
    else:
        rows = (('rebuild_mm', 'Est. travel', GOLD, 4.), ('axes_forward_mm', 'Forward Δ', MINT, 25.),
                ('axes_left_mm', 'Left Δ', PINK, 25.))
    for j, (field, name, color, factor) in enumerate(rows):
        y = 830+54*j
        label(d, 75, y-13, name+('   /   mm' if field != 'rebuilt' else ''), 20, color, 1)
        value = '—'
        if last:
            value = str(last[field]) if field == 'rebuilt' else f'{last[field]:+.3f}'
            if field == 'rebuild_mm' and not last['rebuilt']:
                value = '—'
        label(d, 381, y-13, value, 24, WHITE, 2, 'rm')
        d.line((xpos(0), y, xpos(span), y), fill='#435d78', width=2)
        factor = min(factor, 30./max([.01]+[abs(s[field]) for s in samples]))
        for sample in samples:
            if field == 'rebuild_mm' and not sample['rebuilt']:
                continue
            x, top = xpos(sample['tick']), y-factor*sample[field]
            d.line((x, y, x, top), fill=color, width=5)
            dot(d, (x, top), 5, color)
    cursor = xpos(min(span, max(0, now-start)))
    d.line((cursor, 799, cursor, 964), fill=WHITE, width=2)
    for i, name, anchor in ((0, 'Forward push', 'lm'), (end, 'Lift', 'mm'), (span, 'Release', 'rm')):
        label(d, xpos(i), 989, name, 18, '#bbccdd', 1, anchor)
    if not samples:
        label(d, 927, 855, 'Shared probe' if k == 0 else 'Waiting for an exposure', 21, '#bbccdd', 1, 'mm')
    d.line((1460, 782, 1460, 979), fill='#435d78', width=2)
    if vision:
        readings = ('Event score', 'Memory shift', 'Hidden drift', 'Drift guard')
        values = ['—']*len(readings)
        if samples:
            decision = a['log']['plans'][k]['descent128']
            row = decision['rows'][decision['selected']]
            values = [f"{row['refresh_score']:.3f}", f"{row['memory_shift_deg']:+.2f}°",
                      f"{last['shadow_drift_mm']:.2f} mm" if last['rebuilt'] else '—',
                      'Latched' if last['shadow_stop'] else 'Off']
        for n, (tag, text) in enumerate(zip(readings, values)):
            label(d, 1492, 801+51*n, tag, 20, '#bbccdd', 1)
            label(d, 1845, 801+51*n, text, 22, GOLD if text == 'Latched' else WHITE, 2, 'rm')
    else:
        vector(d, last)


def comparison(items, scene, scale, key, entry, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, entry['title'], f"{entry['split'].title()} {entry['case']:03d}    /    {t/HZ:.3f} s")
    panel(image, items[0], 50, t, scene, scale, 'V148', INDIGO)
    panel(image, items[1], 975, t, scene, scale, 'V168', TEAL)
    traces(d, items[1], min(t, len(items[1]['z']['phase'])), vision=key=='vision')
    focus = entry['tick']
    if t == focus:
        if key == 'joint':
            changes = []
            for field, positive, negative in (('axes_forward_mm', 'forward', 'back'),
                                               ('axes_left_mm', 'left', 'right')):
                value = entry[field]
                if abs(value) > EPS:
                    changes.append(f'{abs(value):.3f} mm {positive if value > 0 else negative}')
            msg = ('Added paddle request   /   '+' and '.join(changes)+' before rate limiting.'
                   if changes else 'The controller kept the inherited paddle request.')
            if changes:
                msg += f"     /     Predicted benefit   {entry['axes_gain_mm']:.3f} mm"
        elif key == 'vision':
            kind = 'Extra RGB-D frame' if entry['extra_frame'] else 'Regular RGB-D frame'
            if entry['shadow_brake']:
                msg = (f"{kind}   /   Estimated hidden neighbor drift   {entry['shadow_drift_mm']:.2f} mm"
                       "   /   The guard blocks positive forward adjustments.")
            elif entry['rebuilt']:
                msg = (f"{kind}   /   Inferred {entry['rebuilt']} of 3 poses   /   "
                       f"Maximum estimated XY travel since last seen   {entry['rebuild_mm']:.3f} mm")
            else:
                msg = f"{kind}   /   Maximum filtered XY shift   {entry['vision_shift_mm']:.3f} mm"
        else:
            msg = 'Follow the remaining strokes to compare goal distance and peak drift.'
        label(d, 50, 1047, f'Tick {t}    /    '+msg, 21, TEAL, 1)
        rate = 'PAUSED'
    else:
        note = ('Est. travel measures inferred XY movement since last seen' if key == 'vision'
                else 'Forward and left increments are requests before rate limiting')
        label(d, 50, 1047, note+'   ·   Peak turn across three bodies   ·   Shorter trials hold the final pose', 20, SUB)
        rate = ('END' if t >= max(len(i['z']['phase']) for i in items)
                else '0.25×' if focus-96 <= t < focus+72 else '1×')
    label(d, 1870, 1047, f'240 Hz    /    {rate}', 20, INK, 2, 'rm')
    return image


def studio(items, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, 'The same controller across four scenes', f'V168    /    {t/HZ:.3f} s')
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
        count = sum(e['global_tick'] <= now and e['extra_frame'] for group in a['rows'] for e in group)
        label(d, dx, y+337, 'Extra frames', 19, SUB, 1)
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
    panels = [dict(split=s, case=0, extra_frames=sum(e['extra_frame'] for group in a['rows'] for e in group),
                   **outcome(a['z'])) for s, a in zip(robot.FAMILIES, items)]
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
                if digest(site/f'v168-{key}.{ext}') != digest(folder/f'film-{key}.{ext}'):
                    raise ValueError('Site copy differs for '+key)
    verify_media(folder, report, ffmpeg)


def publish(out, root, site):
    copies = [(out/'film-index.json', root/'film-index.json')]
    for key in (*KINDS, 'studio'):
        for ext in ('png', 'mp4'):
            src = out/f'film-{key}.{ext}'
            copies.extend(((src, root/src.name), (src, site/f'v168-{key}.{ext}')))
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
