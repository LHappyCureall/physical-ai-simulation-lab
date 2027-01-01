"""V172. Compare measured Franka trials, braking and second-push camera timing."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from tools.belief_video import excess, pair, turns
from object_lab.observations import digest
from pose_lab.audit import read
from tools.brake_video import brake_clock
from pulse_lab.clock import allocate
from pulse_lab.stop import COAST, verify_path
from tools.steady_video import panel, ALERT, BG, INDIGO, INK, NAVY, SUB, TEAL, WHITE
from tools.descent_video import HZ, check
from tools.repeat_video import (
    BLUE, GOLD, MINT, PINK, SIZE, WEB,
    bounds, clock, current_push, dot, encode, label, outcome,
    stage, timeline, trajectory, verify as verify_media,
)


KINDS = ('brake', 'clock', 'gain', 'loss')


def protocol():
    from pulse_lab import robot
    return robot


def start_tick(z, k):
    lo, hi = map(int, z['ticks'][k:k+2])
    return lo+int(np.flatnonzero(z['phase'][lo:hi] == 2)[0])


def exposure_clock(z, log, k, group, model):
    """Compare the same issued stroke with its unmodified midpoint schedule."""
    cmd = z['actions'][k]
    plan = log['plans'][k]
    decision = plan['descent128']
    selected = decision['rows'][decision['selected']]
    refresh = selected['refresh_requested']
    flags = ('refresh_requested', 'extra_frame', 'retimed')
    if any(type(e['tick']) is not int or e['refresh_requested'] is not refresh or
           any(type(e[name]) is not bool for name in flags) for e in group):
        raise ValueError('Invalid or inconsistent exposure metadata')
    regular = [e['tick'] for e in group if not e['extra_frame']]
    duration = round(HZ*(cmd[4]+.16))
    if not any(regular == list(range(48, duration, step)) for step in (8, 16)):
        raise ValueError('Missing or displaced regular sample')
    original = {(a+b)//2 for a, b in zip(regular, regular[1:])
                if refresh and .30*HZ*cmd[4] <= a < HZ*(cmd[4]+.08)}
    assigned = allocate(regular, original, cmd, plan, model=model) if k == 1 else original
    ticks = [e['tick'] for e in group]
    if (len(original) != len(assigned) or ticks != sorted(set(regular)|assigned)
            or any(e['retimed'] != (e['tick'] in assigned-original) for e in group)):
        raise ValueError('Incorrect feedback clock or retiming flag')
    start = start_tick(z, k)
    forces = z['paddle'][start:start+duration]
    if len(forces) != duration or not np.isfinite(forces).all():
        raise ValueError('Missing contact record')
    # A step t impulse first affects the pose at t+1.
    hits = np.flatnonzero(forces.sum(axis=1) > .0001)
    contact = int(hits[0])+1 if len(hits) else None

    def lag(samples):
        if contact is not None:
            return next((i-contact for i in samples if i >= contact), None)

    return dict(start_tick=start, duration_ticks=duration, lift_tick=int(cmd[4]*HZ), regular=regular,
                midpoint=sorted(original), assigned=sorted(assigned), first_contact_tick=contact,
                first_frame_lead_ticks=regular[0]-ticks[0], actual_wait_ticks=lag(ticks),
                midpoint_wait_ticks=lag(sorted(set(regular)|original)))


def displacement(z):
    """Largest current distance of either neighbor from its own initial XY."""
    xy = z['state'][:, 1:, :2].astype(float)
    return 1000.*np.linalg.norm(xy-xy[0], axis=2).max(axis=1)


def observations(z, log, reference, model):
    """Map visual events and post-latch Cartesian commands to measured trial ticks."""
    groups = brake_clock(z, log['events'])
    verify_path(z, log)
    curve = turns(z)
    drift = displacement(z)
    events, schedule = [], None
    for k, group in enumerate(groups):
        if not group:
            continue
        timing = exposure_clock(z, log, k, group, model)
        if k == 1:
            schedule = timing
        path = z.get('brake_path', [])
        cut = max((float(row[-1]) for row in path if z['ticks'][k] <= row[0] < z['ticks'][k+1]), default=0.)
        for e in group:
            tick = e['global_tick']
            if (any(type(e[f]) is not bool for f in ('stop_latched', 'stop_alarm'))
                    or e['stop_body'] not in (1, 2)
                    or not all(type(e[f]) in (int, float) and 0. <= e[f] < float('inf')
                               for f in ('stop_distance_mm', 'stop_rate_mm_tick', 'stop_peak_mm', 'vision_shift_mm'))):
                raise ValueError('Invalid visual brake record')
            sample = {f:e[f] for f in ('extra_frame', 'refresh_requested', 'retimed', 'stop_alarm', 'stop_latched',
                                       'stop_body', 'stop_distance_mm', 'stop_peak_mm', 'stop_rate_mm_tick',
                                       'vision_shift_mm')}
            if e['stop_latched']:
                sample['peak_setpoint_cut_mm'] = cut
            events.append(dict(sample, tick=tick, push=k+1, local_tick=e['tick'],
                               peak_turn_deg=float(curve[tick]), full_drift_mm=float(drift[tick]),
                               v148_drift_mm=float(reference[min(tick, len(reference)-1)])))
    # A trial can end after the shared probe without issuing a second command.
    k = len(z['actions'])-1
    t = start_tick(z, k)
    fallback = dict(push=k+1, tick=t, local_tick=0, peak_turn_deg=float(curve[t]))
    return dict(events=events, fallback=fallback, schedule=schedule)


def collect(root):
    """Validate the complete three-arm roster. The film contrast always uses V148 and full."""
    robot = protocol()
    modes, splits, _ = robot.protocol('paired')
    if tuple(modes) != ('v148', 'v168', 'full') or len(robot.FAMILIES) != 4:
        raise ValueError('Expected V148, V168 and V172 in four scenes')
    model_path = root/'clock/clock.npz'
    with np.load(model_path, allow_pickle=False) as f:
        model = dict(f)
    rows = []
    for split in robot.FAMILIES:
        seed, count = splits[split][:2]
        folder = root/'paired'/split
        if (folder/'complete.txt').read_text().strip() != 'OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete split')
        meta = read(folder/'manifest.json')
        roster = [f'{m}-{i:03d}' for i in range(count) for m in robot.order(modes, split, i)]
        if (count != 27 or meta['recordings'] != roster or meta['online']['CLOCK170'] != digest(model_path)
                or (meta['split'], meta['block'], tuple(meta['modes']), meta['seed']) != (split, 'paired', modes, seed)):
            raise ValueError('Unexpected protocol or clock weights')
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
                    goal, probe, reference = z['goal'], prefix, displacement(z)
                elif not np.array_equal(goal, z['goal']) or not np.array_equal(probe, prefix):
                    raise ValueError('Controllers do not share a recorded probe and goal')
                if mode == 'full':
                    row.update(observations(z, log, reference, model))
            rows.append(row)
    return rows


def select(rows):
    """Select on measured interventions first. Reserve outcome contrasts for gain and loss."""
    def change(r):
        return int(r['full']['success'])-int(r['v148']['success'])

    def choose(key, r, e, title, reason):
        choices[key] = dict(split=r['split'], case=r['case'], v148=r['v148'], full=r['full'],
                            title=title, selection=reason, limit_ratio_drop=excess(r),
                            outcome_change={1:'gain', 0:'unchanged', -1:'loss'}[change(r)], **e)

    def unused(row):
        return all((row['split'], row['case']) != (r['split'], r['case']) for r in choices.values())

    if not rows:
        raise ValueError('No paired trials')
    choices = {}
    events = [(r,e) for r in rows for e in r['events']]
    first = [(r,next(e for e in r['events'] if e['stop_latched'])) for r in rows
             if any(e['stop_latched'] for e in r['events'])]
    if first:
        # Compare the first latch of each trial, never a later sample of a held brake.
        r, e = max(first, key=lambda v:v[1]['peak_setpoint_cut_mm'])
        choose('brake', r, e, 'When Franka limits forward motion', 'first_latch')
    elif events:
        r, e = max(events, key=lambda v:(v[1]['stop_alarm'], v[1]['stop_peak_mm']))
        choose('brake', r, e, 'No brake latch   /   Watching for outward drift', 'no_latch')
    else:
        choose('brake', rows[0], rows[0]['fallback'], 'No visual brake samples   /   Recorded motion', 'no_samples')

    second = [(r, e) for r, e in events if e['push'] == 2]
    moved = [(r, e) for r, e in second if e['retimed']]
    if moved:
        def rank(item):
            row, event = item
            s = row['schedule']
            a, b = s['actual_wait_ticks'], s['midpoint_wait_ticks']
            return (-event['local_tick'], unused(row), a is not None and b is not None,
                    b-a if a is not None and b is not None else 0)
        r, e = max(moved, key=rank)
        if e['local_tick'] < r['schedule']['regular'][0]:
            choose('clock', r, e, 'An earlier look at the second push', 'early_frame')
        else:
            choose('clock', r, e, 'Moving camera samples within the second push', 'retimed')
    elif second:
        r, e = max(second, key=lambda v:(v[1]['extra_frame'], unused(v[0]), -v[1]['local_tick']))
        choose('clock', r, e, 'Second push   /   The camera kept its original schedule', 'no_retiming')
    else:
        r = max(rows, key=unused)
        choose('clock', r, r['fallback'], 'No second-push camera samples   /   Recorded motion', 'no_samples')
    choices['clock']['schedule'] = r['schedule']

    for key, sign in [('gain', 1), ('loss', -1)]:
        flips = [r for r in rows if change(r) == sign]
        stable = [r for r in rows if not change(r) and r['full']['success'] == (sign == 1)]
        row = max(flips or stable or rows, key=lambda r:(unused(r), sign*excess(r)))
        e = max(row['events'], key=lambda q:(q['push'], q['stop_latched'], q['vision_shift_mm']),
                default=row['fallback'])
        title = 'Only V172 passed' if sign == 1 else 'Only V148 passed'
        if not flips:
            title = 'No paired '+key+'   /   Compare the measured margins'
        choose(key, row, e, title, 'paired_'+key if flips else 'margin_comparison')
        worse = row['v148' if sign == 1 else 'full']
        choices[key]['metric'] = 'drift' if worse['peak_mm']/20. > worse['final_mm']/10. else 'goal'
    return choices


def header(d, title, tag):
    d.rectangle((0, 0, 1920, 123), fill=NAVY)
    for j, c in enumerate((BLUE, GOLD, MINT)):
        x = 51+17*j
        d.rounded_rectangle((x, 49-7*j, x+10, 55), 2, fill=c)
    label(d, 117, 39, 'PHYSICAL AI SIMULATION LAB     /     FRANKA IN ISAAC SIM', 19, '#bbccdd', 1)
    label(d, 1870, 39, 'V172    /    CLOSED-LOOP CONTROL', 20, MINT, 2, 'rm')
    label(d, 48, 87, title, 41, WHITE, 1)
    label(d, 1870, 88, tag, 26, WHITE, 2, 'rm')


def readings(d, title, rows):
    d.line((1390, 736, 1390, 983), fill='#435d78', width=2)
    label(d, 1420, 745, title, 23, WHITE, 1)
    for i, (name, value, color) in enumerate(rows):
        y = 805+52*i
        label(d, 1420, y, name, 20, '#c5d7e5', 1)
        label(d, 1840, y, value, 23, color, 2, 'rm')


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
    for j, (name, color, v) in enumerate(zip(('V148','V172'), (BLUE, MINT), values)):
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
    if key == 'brake':
        # Hold the forecast at the first latch even after later camera updates or a new push.
        seen = t >= entry['tick'] and 'stop_peak_mm' in entry
        alert = entry.get('stop_latched', False)
        cut = '—'
        if seen and alert:
            z = items[1]['z']
            end = int(z['ticks'][entry['push']])
            peak = max(float(r[-1]) for r in z['brake_path'] if entry['tick'] <= r[0] < end and r[0] <= t)
            cut = f'{peak:.2f} mm'
        readings(d, 'First V172 brake latch' if alert else 'V172 visual forecast', [
            ('Exposure', f"Tick {entry['tick']}" if seen else '—', PINK),
            ('Visual distance', f"{entry['stop_distance_mm']:.2f} mm" if seen else '—', WHITE),
            ('Forecast', f"{entry['stop_peak_mm']:.2f} mm" if seen else '—', GOLD),
            ('Max setpoint cut', cut, MINT)])
    else:
        counts = [sum(e['global_tick'] <= t for g in a['rows'] for e in g) for a in items]
        readings(d, 'Measured so far', [
            ('V148 peak drift', f"{items[0]['curves'][1][min(t,len(curves[0])-1)]:.2f} mm", BLUE),
            ('V172 peak drift', f"{items[1]['curves'][1][min(t,len(curves[1])-1)]:.2f} mm", MINT),
            ('V148 servo frames', str(counts[0]), BLUE), ('V172 servo frames', str(counts[1]), MINT)])


def camera_clock(d, timing, t):
    """One issued V172 push. The midpoint lane is a schedule, not another trial."""
    local = t-timing['start_tick']
    duration = timing['duration_ticks']
    xpos = lambda i:330+1008*i/duration
    regular = timing['regular']
    contact = timing['first_contact_tick']
    visible = contact is not None and local >= contact
    label(d, 78, 745, 'V172   /   Push 2 RGB-D timing', 23, WHITE, 1)
    for j, (text, color) in enumerate((('Regular',BLUE), ('Midpoint',GOLD), ('Moved',MINT))):
        x = 560+172*j
        dot(d, (x, 745), 7, color)
        label(d, x+15, 745, text, 19, color, 1)
    if visible:
        label(d, 1350, 745, f'Contact +{contact}', 20, PINK, 2, 'rm')
    d.rectangle((xpos(timing['lift_tick']), 786, xpos(duration), 955), fill='#25425f')
    if visible:
        d.line((xpos(contact), 786, xpos(contact), 955), fill=PINK, width=3)
    for j, (name, slots) in enumerate((('Midpoint rule', timing['midpoint']), ('Recorded', timing['assigned']))):
        y = 827+84*j
        label(d, 79, y, name, 21, WHITE, 1)
        d.line((xpos(0), y, xpos(duration), y), fill='#617992', width=2)
        for i in sorted(regular+slots):
            color = BLUE if i in regular else GOLD if i in timing['midpoint'] else MINT
            dot(d, (xpos(i), y), 8, color if i <= local else '#8ca6bf', 0 if i <= local else 2)
    cursor = xpos(min(duration, local))
    d.line((cursor, 786, cursor, 955), fill=WHITE, width=2)
    lead = timing['first_frame_lead_ticks']
    first = regular[0]-lead
    seen = first <= local
    if lead and seen:
        x = xpos(first)
        d.rounded_rectangle((x-24, 865, x+24, 893), 5, fill=MINT)
        label(d, x, 879, f'+{first}', 18, NAVY, 2, 'mm')
        dot(d, (x, 911), 9, MINT)
    for i, text, anchor in ((0,'Push start','lm'), (regular[0],f'First regular +{regular[0]}','mm'),
                            (timing['lift_tick'],'Lift','mm'), (duration, f'+{duration}', 'rm')):
        label(d, xpos(i), 982, text, 18, '#c5d7e5', 1, anchor)

    def delay(field):
        lag = timing[field]
        return f'{1000.*lag/HZ:.1f} ms' if visible and lag is not None and local >= contact+lag else '—'
    n = len(regular)+len(timing['assigned'])
    readings(d, 'Same stroke and frame budget', [
        ('Frames per schedule', str(n), WHITE),
        ('First frame lead', f'{1000.*lead/HZ:.1f} ms' if seen else '—', MINT),
        ('Wait after contact', delay('actual_wait_ticks'), MINT),
        ('Midpoint wait', delay('midpoint_wait_ticks'), GOLD)])


def caption(key, entry):
    if key == 'brake' and entry.get('stop_latched'):
        return (f"Push {entry['push']}   /   First brake latch at +{entry['local_tick']}   /   "
                f"Neighbor {entry['stop_body']}   /   Forward speed cap falls to zero over {COAST} ticks")
    if key == 'brake' and 'stop_peak_mm' in entry:
        return f"Push {entry['push']}   /   Projected drift {entry['stop_peak_mm']:.2f} mm   /   No path brake latched"
    if key == 'clock' and entry['schedule']:
        lead = entry['schedule']['first_frame_lead_ticks']
        effect = f'First exposure {1000.*lead/HZ:.1f} ms earlier' if lead else 'First exposure unchanged'
        return (f"Push 2   /   Camera +{entry['local_tick']}   /   {effect}   /   "
                'Same frame budget as the midpoint rule')
    if key in ('brake', 'clock'):
        return 'No matching exposure in this panel   /   Compare recorded motion from the push start'
    return f"V172 push {entry['push']}   /   Compare final goal error and drift over the entire trial"


def comparison(items, scene, scale, key, entry, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, entry['title'], f"{entry['split'].title()} {entry['case']:03d}    /    {t/HZ:.3f} s")
    panel(image, items[0], 50, t, scene, scale, 'V148', INDIGO)
    panel(image, items[1], 975, t, scene, scale, 'V172', TEAL)
    d.rounded_rectangle((50, 706, 1870, 1013), 17, fill=NAVY)
    timing = entry.get('schedule')
    show_clock = timing and t >= timing['start_tick']
    if show_clock:
        camera_clock(d, timing, t)
    else:
        motion(d, items, t, key, entry)
    focus = entry['tick']
    if t == focus:
        label(d, 50, 1047, f'Tick {t}    /    '+caption(key, entry), 21, TEAL, 1)
        rate = 'PAUSED'
    else:
        note = 'Peak turn across three bodies per push   ·   Shorter trials hold the final pose'
        if show_clock:
            note = 'Local ticks from push start   ·   Hollow circles mark scheduled frames   ·   Contact marks the first observable impulse'
        elif key == 'brake':
            note = 'Setpoint cut measures the peak reduction in commanded travel   ·   Objects can keep moving after a brake latch'
        label(d, 50, 1047, note, 20, SUB)
        rate = ('END' if t >= max(len(i['z']['phase']) for i in items)
                else '0.25×' if focus-96 <= t < focus+72 else '1×')
    label(d, 1870, 1047, f'240 Hz    /    {rate}', 20, INK, 2, 'rm')
    return image


def studio(items, t):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)
    header(d, 'The same controller across four scenes', f'V172    /    {t/HZ:.3f} s')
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
            for item in items:
                item['drift'] = displacement(item['z'])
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
                if digest(site/f'v172-{key}.{ext}') != digest(folder/f'film-{key}.{ext}'):
                    raise ValueError('Site copy differs for '+key)
    verify_media(folder, report, ffmpeg)


def publish(out, root, site):
    copies = [(out/'film-index.json', root/'film-index.json')]
    for key in (*KINDS, 'studio'):
        for ext in ('png', 'mp4'):
            src = out/f'film-{key}.{ext}'
            copies.extend(((src, root/src.name), (src, site/f'v172-{key}.{ext}')))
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
