"""V176. Compare recorded Franka recoveries to V172 and publish five verified films."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from focus_lab.score_trace import fingerprint
from object_lab.observations import digest
from pose_lab.audit import read
from pulse_lab.stop import verify_path
from tools.belief_video import turns
from tools.brake_video import brake_clock
from tools.descent_video import HZ, check
from tools.pulse_video import displacement, readings, start_tick
from tools.steady_video import panel, ALERT, BG, INDIGO, INK, NAVY, SUB, TEAL, WHITE
from tools.repeat_video import (
    BLUE, GOLD, MINT, PINK, SIZE, WEB,
    bounds, clock, current_push, dot, encode, label, outcome, overhead,
    stage, timeline as motion_timeline, trajectory, verify as verify_media,
)


KINDS = ('topup', 'side', 'gain', 'loss')


def protocol():
    from regain_lab import robot
    return robot


def timeline(last, focus):
    """A planner stop can occur at the final recorded state without a new stroke."""
    if focus == last and last > 0:
        slow = max(0, last-96)
        ticks = list(range(0, slow, 8))+list(range(slow, last, 2))
        return ticks+[last]*75, len(ticks)
    return motion_timeline(last, focus)


def proposed(commands, action):
    """Count candidates and check against the command that survived the descent review."""
    if not commands:
        return 0, False
    commands = np.asarray(commands, dtype=float)
    if (commands.shape != (len(commands), 5) or not np.isfinite(commands).all()
            or np.any(commands[:, 4] <= 0.)):
        raise ValueError('Malformed recovery proposal')
    match = action is not None and np.any(np.all(np.abs(commands-action) <= 1.e-7, axis=1))
    return len(commands), bool(match)


def lateral(z):
    """Signed error along the left normal to the original goal heading."""
    direction = z['goal']-z['state'][0, 0, :2]
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length <= 1.e-8:
        raise ValueError('Undefined cross-track axis')
    normal = np.array([-direction[1], direction[0]])/length
    return 1000.*((z['goal']-z['state'][:, 0, :2])@normal)


def observations(z, log):
    groups = brake_clock(z, log['events'])
    verify_path(z, log)
    events = []
    cross = lateral(z)
    n = len(z['actions'])
    if not n or len(log['plans']) not in (n, n+1):
        raise ValueError('Missing plan or probe')
    for k, plan in enumerate(log['plans']):
        action = z['actions'][k] if k < n else None
        if (action is None and plan['commands'] or action is not None and
                (not plan['commands'] or not np.array_equal(plan['commands'][0], action))):
            raise ValueError('Plan differs from executed stroke')
        if k == 0:
            continue
        stamp = int(z['ticks'][k])
        if stamp > len(z['phase']):
            raise ValueError('Decision beyond the recording')
        info = plan.get('regain') or {}
        topup = info.get('topup') or {}
        count, matched = proposed(topup.get('commands', []), action)
        sides, side = proposed(info.get('side', []), action)
        _, added = proposed(info.get('added', []), action)
        previous = groups[k-1][-1] if groups[k-1] else {}
        hint = previous.get('runout173')
        request = bool(hint and hint['request'])
        if count and not (request and previous.get('stop_latched') and hint['supported']):
            raise ValueError('Top-up without a supported visual brake')
        if hint and not np.isfinite([hint['gap_mm'], hint['amount_mm']]).all():
            raise ValueError('Missing post-brake estimate')
        end = int(z['ticks'][k+1]) if action is not None else len(z['phase'])
        contact = None
        focus = stamp
        if action is not None:
            start = start_tick(z, k)
            stop = start+int(action[4]*HZ)
            impulses = z['paddle'][start:stop, 0]
            if not np.isfinite(impulses).all() or len(impulses) != stop-start or stop > end:
                raise ValueError('Missing target contact trace')
            hits = np.flatnonzero(impulses > .0001)
            if len(hits):
                contact = int(start+hits[0]+1)
            focus = contact or (start+stop)//2
        events.append(dict(push=k+1, tick=focus, contact_tick=contact, decision_tick=stamp,
                           end_tick=end, dispatched=action is not None,
                           added_match=added, topup_count=count, topup_match=matched, side_count=sides,
                           side_match=side, topup_request=request,
                           brake_tick=previous['global_tick'] if hint else None,
                           predicted_mm=hint['gap_mm'] if hint else None,
                           requested_mm=hint['amount_mm'] if request else None,
                           initial_side_mm=float(cross[stamp]), final_side_mm=float(cross[end])))
    return dict(events=events, fallback=dict(push=1, tick=start_tick(z, 0)+1))


def collect(root):
    """Validate the complete three-arm roster. The films contrast V172 with V176."""
    robot = protocol()
    modes, splits, _ = robot.protocol('paired')
    if tuple(modes) != ('v148', 'v172', 'full') or len(robot.FAMILIES) != 4:
        raise ValueError('Expected V148, V172 and V176 in four scenes')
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
                    if mode == 'full':
                        z.update(servo_delta=f['servo_delta'], paddle=f['paddle'])
                        if 'brake_path' in f:
                            z['brake_path'] = f['brake_path']
                if (not np.array_equal(z['ticks'], log['ticks']) or not np.isfinite(z['goal']).all()
                        or not np.array_equal(z['actions'], log['actions'])):
                    raise ValueError('Invalid goal or command log')
                row[mode] = outcome(z)
                prefix = z['state'][:int(z['ticks'][1])+1]
                if mode == 'v148':
                    goal, probe = z['goal'], prefix
                elif not np.array_equal(goal, z['goal']) or not np.array_equal(probe, prefix):
                    raise ValueError('Controllers do not share a recorded probe and goal')
                if mode == 'full':
                    row.update(observations(z, log))
            rows.append(row)
    return rows


def select(rows):
    """Choose the actual command matches first. Flag proposals that were never issued."""
    if not rows:
        raise ValueError('No paired trials')
    choices = {}

    def change(r):
        return int(r['full']['success'])-int(r['v172']['success'])

    def drop(r):
        def ratio(m):
            return max(r[m]['final_mm']/10., r[m]['peak_mm']/20.)
        return ratio('v172')-ratio('full')

    def unused(row):
        return all((row['split'], row['case']) != (r['split'], r['case']) for r in choices.values())

    def choose(key, r, e, title, reason):
        choices[key] = dict(split=r['split'], case=r['case'], v148=r['v148'], v172=r['v172'],
                            full=r['full'], title=title, selection=reason, limit_ratio_drop=drop(r),
                            outcome_change={1:'gain', 0:'unchanged', -1:'loss'}[change(r)], **e)

    events = [(r, e) for r in rows for e in r['events']]
    for key, subject in (('topup', 'Post-brake push'), ('side', 'Lateral recovery')):
        def rank(item):
            row, e = item
            magnitude = (e['requested_mm'] or 0.) if key == 'topup' else abs(e['initial_side_mm'])
            return (e[key+'_match'], e[key+'_count'] > 0, e['added_match'], e['contact_tick'] is not None,
                    unused(row), magnitude)

        eligible = [(r,e) for r,e in events if e[key+'_count'] or key == 'topup' and e['topup_request']]
        if eligible:
            r, e = max(eligible, key=rank)
            if e[key+'_match']:
                reason, title = 'command_match', subject+'   /   Executed command matches'
            elif e[key+'_count']:
                reason, title = 'not_selected', subject+'   /   Proposal declined'
            else:
                reason, title = 'request_only', 'Post-brake request   /   No candidate generated'
        else:
            r = max(rows, key=unused)
            e = next((e for e in reversed(r['events']) if e['dispatched']), r['fallback'])
            reason, title = 'no_proposal', subject+'   /   No proposal in the panel'
        choose(key, r, e, title, reason)
        choices[key]['metric'] = 'goal'

    for key, sign in [('gain', 1), ('loss', -1)]:
        flips = [r for r in rows if change(r) == sign]
        stable = [r for r in rows if not change(r) and r['full']['success'] == (sign == 1)]
        row = max(flips or stable or rows, key=lambda r:(unused(r), sign*drop(r)))
        event = next((e for e in reversed(row['events']) if e['dispatched']), row['fallback'])
        title = 'V176 passed   /   V172 failed' if sign == 1 else 'V176 failed   /   V172 passed'
        if not flips:
            title = 'No paired '+key+'   /   Measured margins'
        choose(key, row, event, title, 'paired_'+key if flips else 'margin_comparison')
        worse = row['v172' if sign == 1 else 'full']
        choices[key]['metric'] = 'drift' if worse['peak_mm']/20. > worse['final_mm']/10. else 'goal'
    return choices


def header(d, title, tag):
    d.rectangle((0, 0, 1920, 123), fill=NAVY)
    for j, c in enumerate((BLUE, GOLD, MINT)):
        x = 51+17*j
        d.rounded_rectangle((x, 49-7*j, x+10, 55), 2, fill=c)
    label(d, 117, 39, 'PHYSICAL AI SIMULATION LAB     /     FRANKA IN ISAAC SIM', 19, '#bbccdd', 1)
    label(d, 1870, 39, 'V176    /    CLOSED-LOOP CONTROL', 20, MINT, 2, 'rm')
    label(d, 48, 87, title, 41, WHITE, 1)
    label(d, 1870, 88, tag, 26, WHITE, 2, 'rm')


def motion(d, items, t, key, entry):
    """Draw measured XY distances at the same elapsed time across both trials."""
    goal = entry.get('metric') == 'goal'
    limit = 10. if goal else 20.
    label(d, 78, 745, 'Distance to goal' if goal else 'Largest current neighbor drift', 23, WHITE, 1)
    curves = [a['curves'][0] if goal else a['drift'] for a in items]
    size = max(map(len, curves))-1
    values = [s[:t+1] for s in curves]
    upper = max(limit+5., max(np.max(s) for s in values)+2.)
    upper = 5.*np.ceil(upper/5.)
    xpos = lambda j:158+1194*j/size
    ypos = lambda v:957-164*v/upper
    for level in (0., limit, upper):
        y = ypos(level)
        color = GOLD if level == limit else '#98b4ce'
        if level or ypos(0.)-ypos(limit) >= 23:
            label(d, 139, y, f'{level:.0f}', 18, color, 2, 'rm')
        if level == limit:
            for x in range(158, 1350, 22):
                d.line((x, y, x+11, y), fill=color, width=2)
        else:
            d.line((158, y, 1352, y), fill='#425c76', width=2)
    for j in range(6):
        x = xpos(size*j/5.)
        label(d, x, 985, f'{size*j/(5*HZ):.1f} s', 18, '#c5d7e5', 2, 'mm')
    label(d, 1355, 745, f'{limit:.0f} mm  '+('at finish' if goal else 'limit'), 20, GOLD, 1, 'rm')
    for j, (name, color, v) in enumerate(zip(('V172','V176'), (BLUE, MINT), values)):
        x = 544+254*j
        dot(d, (x, 745), 7, color)
        label(d, x+17, 745, f'{name}  {v[-1]:.2f} mm', 20, color, 2)
        xx, yy = xpos(np.arange(len(v))), ypos(v)
        if len(v) > 1:
            d.line(np.column_stack((xx, yy)).ravel().tolist(), fill=color, width=5-j*2)
        dot(d, (xx[-1], yy[-1]), 7-j*2, color)
    if t >= entry['tick']:
        x = xpos(entry['tick'])
        d.line((x, 785, x, 961), fill=PINK, width=2)
        dot(d, (x, ypos(values[1][entry['tick']])), 10, PINK, 3)
    if key in ('topup','side') and entry['selection'] != 'no_proposal':
        decision = entry['decision_tick']
        now = min(t, entry['end_tick'])
        count = entry[key+'_count']
        if not entry['dispatched']:
            status = 'No stroke'
        elif entry[key+'_match']:
            status = 'Match'
        else:
            status = 'Other'
        if key == 'topup':
            visible = t >= entry['brake_tick']
            first = ('Brake forecast', f"{entry['predicted_mm']:.2f} mm" if visible else '—', GOLD)
            second = ('Requested travel', f"{entry['requested_mm']:.2f} mm" if visible else '—', MINT)
        else:
            cross = items[1]['side']
            first = ('Initial side error', f"{cross[decision]:+.2f} mm" if t >= decision else '—', GOLD)
            second = ('Side error', f"{cross[now]:+.2f} mm" if t >= decision else '—', MINT)
        readings(d, f"V176   /   Decision {entry['push']}", [
            first, second, ('Proposals', str(count) if t >= decision else '—', WHITE),
            ('Command', status if t >= entry['tick'] else '—', PINK)])
    else:
        counts = [sum(e['global_tick'] <= t for g in a['rows'] for e in g) for a in items]
        readings(d, 'Measured so far', [
            ('V172 peak drift', f"{items[0]['curves'][1][min(t,len(curves[0])-1)]:.2f} mm", BLUE),
            ('V176 peak drift', f"{items[1]['curves'][1][min(t,len(curves[1])-1)]:.2f} mm", MINT),
            ('V172 servo frames', str(counts[0]), BLUE), ('V176 servo frames', str(counts[1]), MINT)])


def caption(key, entry):
    reason = entry['selection']
    if reason == 'no_proposal':
        return 'No matching proposal   /   Showing the measured trajectory'
    if reason == 'request_only':
        return 'A brake requested more travel   /   No follow-up command was generated from this request'
    if reason == 'not_selected':
        status = 'Another command was executed' if entry['dispatched'] else 'No stroke was executed'
        count = entry[key+'_count']
        name = 'proposal' if count == 1 else 'proposals'
        return f"Decision {entry['push']}   /   {count} {name}   /   {status}"
    if reason == 'command_match':
        source = 'New candidate' if entry['added_match'] else 'Matching candidate'
        focus = 'First target impulse' if entry['contact_tick'] is not None else 'No target impulse during push'
        return f"Push {entry['push']}   /   {source} matched the issued command   /   {focus}"
    return f"V176 push {entry['push']}   /   Compare goal error at the finish and peak drift over the entire trial"


def comparison(items, scene, scale, key, entry, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, entry['title'], f"{entry['split'].title()} {entry['case']:03d}    /    {t/HZ:.3f} s")
    panel(image, items[0], 50, t, scene, scale, 'V172', INDIGO)
    # The inherited panel labels only V148 as reference.
    d.rectangle((197, 162, 395, 208), fill=WHITE)
    label(d, 205, 185, 'Reference', 23, SUB, 1)
    panel(image, items[1], 975, t, scene, scale, 'V176', TEAL)
    d.rounded_rectangle((50, 706, 1870, 1013), 17, fill=NAVY)
    motion(d, items, t, key, entry)
    focus = entry['tick']
    if t == focus:
        label(d, 50, 1047, f'Tick {t}    /    '+caption(key, entry), 21, TEAL, 1)
        rate = 'PAUSED'
    else:
        note = 'Peak turn across three bodies per push   ·   Shorter trials hold the final pose'
        if key == 'topup':
            note = 'Requested travel refers to target motion   ·   A proposal can be rejected during approach'
        elif key == 'side':
            note = 'Positive side error points left of the original goal heading   ·   Readout holds at the end of this stroke'
        label(d, 50, 1047, note, 20, SUB)
        rate = ('END' if t >= max(len(i['z']['phase']) for i in items)
                else '0.25×' if focus-96 <= t < focus+72 else '1×')
    label(d, 1870, 1047, f'240 Hz    /    {rate}', 20, INK, 2, 'rm')
    return image


def studio(items, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, 'The same controller across four scenes', f'V176    /    {t/HZ:.3f} s')
    for index, a in enumerate(items):
        x, y = 50+925*(index%2), 137+440*(index//2)
        z = a['z']
        now = min(t, len(z['phase']))
        d.rounded_rectangle((x, y, x+895, y+416), 17, fill=WHITE)
        if a['paths']:
            j = int(np.searchsorted(z['studio_ticks'], now, side='right')-1)
            if j < 0:
                raise ValueError('Missing first studio exposure')
            with Image.open(a['paths'][j]) as src:
                if src.size != (960, 540):
                    raise ValueError('Unexpected studio resolution')
                capture = src.convert('RGB').resize((664, 374), Image.Resampling.LANCZOS)
        else:
            capture = overhead(a, now, a['scene'], a['scale']).resize((588, 374), Image.Resampling.LANCZOS)
        image.paste(capture, (x+20, y+21))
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
    source = 'Isaac Sim studio captures' if items[0]['paths'] else 'Overhead replay from recorded 3D poses'
    label(d, 50, 1041, source+'   ·   First trial per scene   ·   Shorter runs hold the final image', 20, SUB)
    label(d, 1870, 1041, 'Goal ≤ 10 mm     /     Peak drift ≤ 20 mm', 20, INK, 1, 'rm')
    return image


def pair(root, entry):
    items = [trajectory(root, entry['split'], entry['case'], mode) for mode in ('v172', 'full')]
    a, b = (item['z'] for item in items)
    if fingerprint(a) != fingerprint(b) or not np.array_equal(a['goal'], b['goal']):
        raise ValueError('Recorded probes or goals differ')
    return items


def build(root, selection, out=None, ffmpeg='ffmpeg'):
    robot = protocol()
    films = {}
    for key in KINDS:
        entry = films[key] = selection[key].copy()
        items = pair(root, entry)
        if any(outcome(a['z']) != entry[k] for a, k in zip(items, ('v172', 'full'), strict=True)):
            raise ValueError('Outcome changed between selection and encode')
        last = max(len(i['z']['phase']) for i in items)
        ticks, poster = timeline(last, entry['tick'])
        clock(entry, ticks, poster, 30, items)
        if out is not None:
            for item in items:
                item['drift'] = displacement(item['z'])
                item['side'] = lateral(item['z'])
                item['turns'] = turns(item['z'])
            scene = robot.arm_layout(entry['split'])
            scale = bounds(items)
            encode(out, key, entry, ticks, lambda t:comparison(items, scene, scale, key, entry, t), ffmpeg)

    items = [trajectory(root, s, 0, 'full') for s in robot.FAMILIES]
    panels = [dict(split=s, case=0, extra_frames=sum(e['extra_frame'] for group in a['rows'] for e in group),
                   **outcome(a['z'])) for s, a in zip(robot.FAMILIES, items)]
    recorded = [bool(len(a['z']['studio_ticks'])) for a in items]
    if any(recorded) and not all(recorded):
        raise ValueError('Incomplete studio capture roster')
    source = 'studio' if all(recorded) else 'overhead_replay'
    entry = films['studio'] = dict(panels=panels, source=source)
    last = max(len(a['z']['phase']) for a in items)
    ticks = list(range(0, last, 16))+[last]*45
    midpoints = [np.mean(np.flatnonzero(a['z']['phase'][:int(a['z']['ticks'][1])] == 2)) for a in items]
    poster = int(np.argmin(np.abs(np.asarray(ticks)-np.median(midpoints))))
    clock(entry, ticks, poster, 15, items)
    for a, s in zip(items, robot.FAMILIES):
        paths = sorted((root/'paired'/s/'frames').glob('*.jpg'))
        if any(p.name != f'{i:05d}.jpg' for i, p in enumerate(paths)):
            raise ValueError('Studio frames out of order')
        if source == 'studio':
            check(a['log'], a['z'], paths)
        elif paths:
            raise ValueError('Unexpected frames without a studio clock')
        else:
            a.update(scene=robot.arm_layout(s), scale=bounds([a]))
        a['paths'] = paths
    if out is not None:
        encode(out, 'studio', entry, ticks, lambda t:studio(items, t), ffmpeg)
    return dict(films=films)


def verify(folder, report, ffmpeg, site=None):
    if site is not None:
        for key in report['films']:
            for ext in ('mp4', 'png'):
                if digest(site/f'v176-{key}.{ext}') != digest(folder/f'film-{key}.{ext}'):
                    raise ValueError('Site copy differs for '+key)
    verify_media(folder, report, ffmpeg)


def publish(out, root, site):
    copies = [(out/'film-index.json', root/'film-index.json')]
    for key in (*KINDS, 'studio'):
        for ext in ('png', 'mp4'):
            src = out/f'film-{key}.{ext}'
            copies.extend(((src, root/src.name), (src, site/f'v176-{key}.{ext}')))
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
