"""Compose a V144 paired Franka film from synchronized studio, RGB-D and servo logs."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from brake_lab.robot import FAMILIES
from tools.phase_video import poster as lift_sample
from tools.focus_video import correction, latest
from focus_lab.score_trace import fingerprint, load, reconstruct
from pose_lab.audit import read
from tools.descent_video import BODIES, HZ, STAGES, approach, camera, check
from tools.passage_video import plan_map
from tools.refine_video import BASE, FPS, PANEL, SIZE, series, signals
from tools.sequence_video import BG, EDGE, INK, MINT, RED, SUB, YELLOW, font
from unified_lab.arm_score import _scan


def brake_clock(z,events):
    """Align each stroke-local request to its physical servo exposure."""
    if len(events)!=len(z['ticks'])-1 or not events or events[0]:
        raise ValueError('Incomplete brake event roster')
    clock = []
    rows = []
    for k,group in enumerate(events):
        a,b = map(int,z['ticks'][k:k+2])
        phase = z['phase'][a:b]
        start = a+int(np.flatnonzero(phase==2)[0])
        entries = []
        for q in group:
            t = start+q['tick']
            if (t>=b or t<start or z['phase'][t] not in (2,3)
                    or (clock and clock[-1]>=t) or (q['trim_mm']>0. and not q['latched'])):
                raise ValueError('Invalid brake event')
            clock.append(t)
            entries.append(dict(q,global_tick=t))
        rows.append(entries)
    if not np.array_equal(clock,z['servo_ticks']):
        raise ValueError('Camera and brake clocks disagree')
    return rows


def feedback(rows,k,t):
    """Never carry a previous stroke's trim into the next approach."""
    if k>=len(rows):
        return None
    return next((q for q in reversed(rows[k]) if q['global_tick']<=t),None)


def poster(z,rows):
    """Prefer a recorded intervention, then the largest observed forecast."""
    options = []
    for k,group in enumerate(rows):
        for q in group:
            i = int(np.searchsorted(z['studio_ticks'],q['global_tick']))
            if i>=len(z['studio_ticks']):
                continue
            t = z['studio_ticks'][i]
            if t>=z['ticks'][k+1] or t>=len(z['phase']) or z['phase'][t] not in (2,3):
                continue
            last = feedback(rows,k,t)
            options.append((last['latched'],last['trim_mm'],last['forecast_mm'],-i))
    return -max(options)[-1] if options else lift_sample(z)


def chart(draw, text, curves, ticks, t, done):
    current, baseline = curves
    text(36, 698, 'PEAK NEIGHBOR DRIFT    /    mm', 18, SUB, 1)
    text(389, 698, 'V140    measured', 18, BASE, 1)
    text(589, 698, 'V144    measured', 18, MINT, 1)
    text(996, 698, f'V144   {t/HZ:.2f} s', 20, INK, 2, 'rm')
    length = max(len(current[0]), len(baseline[0]))-1
    scale = max(25., 1.08*current[1].max(), 1.08*baseline[1].max())
    for level in (20, 15, 10, 5, 0):
        y = 865-137*level/scale
        text(76, y, str(level), 16, YELLOW if level==20 else SUB, 2, 'rm')
        draw.line((92, y, 995, y), fill=YELLOW if level==20 else EDGE)
    for mark in ticks[1:-1]:
        x = 92+903*mark/length
        draw.line((x, 728, x, 864), fill=EDGE)
    for data, color in ((baseline, BASE), (current, MINT)):
        series(draw, 92, 728, 903, 137, data[1], length if done else t, length, scale, color)


def control_panel(image, draw, text, z, events, t, k, plans, pick, done):
    draw.rounded_rectangle((1016, 116, 1564, 656), 13, fill=PANEL)
    rgb, stamp, kind, _ = camera(z,t)
    record = events.get(stamp)
    text(1038, 144, 'OVERHEAD RGB-D', 17, SUB, 1)
    text(1542, 144, f'{stamp/HZ:.2f} s', 18, MINT, 2, 'rm')
    image.paste(Image.fromarray(rgb).resize((320,180),Image.Resampling.LANCZOS),(1038,164))
    text(1377, 191, 'Servo mask' if kind=='Visual feedback' else kind, 18, INK, 1)
    if record:
        seen = record['primary']
        n = record['valid']
    else:
        seen = n = int(np.isfinite(z['observed'][latest(z['ticks'],stamp)]).all(axis=1).sum())
    text(1377, 248, 'Top / fused poses', 17, SUB)
    text(1377, 295, f'{seen} → {n}', 29, MINT if n==3 else YELLOW, 2)
    draw.line((1038, 367, 1542, 367), fill=EDGE)
    if done:
        k = len(z['actions'])-1
    current = feedback(events['brakes'],k,t)
    recovering = plans[k].get('recovery',{}).get('active',False)
    status,color = ('Recovery plan',YELLOW) if recovering else ('Monitoring',MINT)
    if not k:
        status,color = 'Shared probe',SUB
    elif current and current['latched']:
        status,color = 'Brake engaged' if t<len(z['phase']) and z['phase'][t] in (2,3) and not done else 'Braked',YELLOW
    elif current is None and pick is None and not done:
        status,color = 'No push',SUB
    elif current is None and not recovering:
        status,color = 'Awaiting contact',SUB
    elif current and done:
        status,color = 'Last sample',SUB
    text(1038, 399, f'PUSH {k+1}    /    BRAKING',17,SUB,1)
    text(1542, 399, status,19,color,1,'rm')
    values = [(name,current[key] if current else None) for name,key in (
        ('Drift estimate','drift_mm'),('Projected peak','forecast_mm'),('Extra trim','trim_mm'))]
    scale = max(25.,*(v or 0. for _,v in values))
    for j,(name,v) in enumerate(values):
        y = 452+56*j
        c = MINT if j<2 else YELLOW
        if v is not None and v>20. and j<2:
            c = RED
        text(1038,y,name,18,INK)
        draw.line((1195,y,1385,y),fill=EDGE,width=5)
        if v is not None:
            draw.line((1195,y,1195+190*v/scale,y),fill=c,width=6)
        x = 1195+190*20./scale
        if j<2:
            draw.line((x,y-10,x,y+10),fill=SUB)
        text(1542,y,'—' if v is None else f'{v:.2f} mm',20,c if v is not None else SUB,2,'rm')
    note = 'Neighbor limit    /    20 mm'
    if current:
        note = f"Visible neighbors   {current['visible']}/2    ·    Sample   {current['global_tick']/HZ:.2f} s"
    text(1038,620,note,18,SUB)


def frame(studio, z, plans, curves, events, split, t, done=False):
    image = Image.new('RGB', SIZE, BG)
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=19, color=INK, style=0, anchor='lm'):
        draw.text((x, y), s, font=font(size, style), anchor=anchor, fill=color)

    k = min(latest(z['ticks'], t), len(plans)-1)
    plan = plans[k]
    pick, stage, last = approach(plan, t)
    group = split.upper()+(' LANE' if split in ('west', 'east') else ' FRICTION')
    text(36, 29, 'PHYSICAL AI SIMULATION LAB     /     V144', 18, MINT, 1)
    text(36, 76, 'Franka   /   Braking with RGB-D feedback', 36, INK, 1)
    text(1564, 32, f'ISAAC SIM    /    {group}    /    PAIR 000', 19, SUB, 2, 'rm')
    text(1564, 77, 'Shared first push    ·    240 Hz physics', 21, INK, 0, 'rm')
    image.paste(studio, (36, 116))
    candidate = plan['horizon']['finalists'][pick] if pick is not None else None
    forecast = plan['descent128']['rows'][pick]['phase'] if candidate else None
    proposal = dict(predicted=np.asarray(forecast['xy_mm'])*.001) if candidate else plan
    plan_map(image, z, proposal, k, t, done or candidate is None)
    dist, peak = curves[0][0][t], curves[0][1][t]
    draw.rounded_rectangle((750, 394, 980, 482), 9, fill=BG)
    text(765, 417, 'Goal error', 17, SUB, 1)
    text(966, 417, f'{dist:.2f} mm', 21, MINT if dist <= 10 else INK, 2, 'rm')
    text(765, 458, 'Peak drift', 17, SUB, 1)
    text(966, 458, f'{peak:.2f} mm', 21, MINT if peak <= 20 else RED, 2, 'rm')
    control_panel(image, draw, text, z, events, t, k, plans, pick, done)
    chart(draw, text, curves, z['ticks'], t, done)
    if done:
        ok = dist <= 10 and peak <= 20
        title = 'Joint success' if ok else ('Drift limit exceeded' if peak > 20 else 'Outside goal')
        text(1038, 698, 'FINAL    /    10 mm GOAL    /    20 mm DRIFT LIMIT', 17, SUB, 1)
        text(1038, 746, title, 32, MINT if ok else RED, 1)
        for j, (name, a, color) in enumerate((('V140', curves[1], BASE), ('V144', curves[0], MINT))):
            text(1038, 803+j*40, name, 20, color, 1)
            text(1542, 803+j*40, f'{a[0][-1]:.2f} mm error   /   {a[1][-1]:.2f} mm peak',
                 19, INK, 2, 'rm')
    else:
        phase = STAGES[int(z['phase'][min(t, len(z['phase'])-1)])]
        if stage == 'Retreat to park':
            phase = stage
        label = BODIES[candidate['body']].upper() if candidate else ('STOP' if k else 'SHARED PROBE')
        text(1038, 698, f'PUSH {k+1}/5   {label}', 17, SUB, 1)
        if candidate:
            p = forecast['breach']
            probability = '<0.1%' if 0. < p < .001 else f'{p:.1%}'
            text(1542, 698, f'Pre-push risk   {probability}', 17, SUB, 0, 'rm')
            price = plan['descent128']['rows'][pick]['rl_m']*1000.
            text(1542, 746, f"RL cost {price:+.2f} mm", 18, YELLOW, 2, 'rm')
        text(1038, 746, phase, 30, INK, 1)
        delta = correction(z, t)
        if delta is not None:
            delta = np.where(abs(delta)<.005,0.,delta)
            text(1038, 799, f"Requested offset    /    {plan['requested_hz']:g} Hz feedback", 20, SUB)
            text(1038, 844, f'Along  {delta[0]:+.2f} mm     Left  {delta[1]:+.2f} mm', 20, MINT, 2)
        else:
            note = stage or 'Probe the target and measure its response'
            if k and candidate is None:
                note = 'No further push dispatched'
            elif k == 1 and last is None:
                note = 'Three exposures after the shared probe'
            text(1038, 799, note, 20, MINT)
            text(1038, 844, f"Tool height   {1000.*z['tcp'][t, 2]:.1f} mm", 20, SUB, 2)
    return image


def encode(root, split, out=None, ffmpeg='ffmpeg'):
    folder = root/'paired'/split
    out = out or root
    target, preview = (out/f'{split}-pair.{suffix}' for suffix in ('mp4', 'png'))
    if split not in FAMILIES or target.exists() or preview.exists():
        raise ValueError('Use a fresh family output')
    if (folder/'complete.txt').read_text().strip() != 'OK' or (folder/'failed.txt').exists():
        raise ValueError('Incomplete family')
    meta = read(folder/'manifest.json')
    if (meta['block'], meta['split'], meta['studio_fps'], meta['shared_probe']) != ('paired', split, FPS, True):
        raise ValueError('Unexpected capture')
    z, log = load(folder/'full-000', (split, 0, 'full'))
    baseline, _ = load(folder/'v140-000', (split, 0, 'v140'))
    for key in ('initial', 'goal'):
        np.testing.assert_array_equal(z[key], baseline[key])
    if fingerprint(z) != fingerprint(baseline):
        raise ValueError('The two arms have different recorded probes')
    curves = signals(z), signals(baseline)
    frames = sorted((folder/'frames').glob('*.jpg'))
    check(log, z, frames)
    if any(p.name != f'{i:05d}.jpg' for i, p in enumerate(frames)):
        raise ValueError('Missing or out-of-order studio exposure')
    scan = _scan(folder/'scan.npz', meta['scan_sha256'])
    metrics = reconstruct(z, 'full', scan)[-1]
    events = {r['tick']:r for field in ('pre', 'servo') for r in metrics[field]}
    events['brakes'] = brake_clock(z,log['events'])
    still = poster(z,events['brakes'])
    out.mkdir(parents=True, exist_ok=True)
    args = [ffmpeg, '-n', '-loglevel', 'error', '-filter_threads', '1', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', '1600x900', '-r', str(FPS), '-threads', '1', '-i', '-',
            '-an', '-c:v', 'libx264', '-threads:v', '1', '-pix_fmt', 'yuv420p', '-crf', '16',
            '-movflags', '+faststart', str(target)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for i, (t, jpg) in enumerate(zip(z['studio_ticks'], frames, strict=True)):
            with Image.open(jpg) as photo:
                studio = photo.convert('RGB')
            if studio.size != (960, 540):
                raise ValueError('Unexpected studio resolution')
            picture = frame(studio, z, log['plans'], curves, events, split, int(t))
            if i == still:
                picture.save(preview)
            encoder.stdin.write(picture.tobytes())
        end = frame(studio, z, log['plans'], curves, events, split, len(z['state'])-1, True).tobytes()
        for _ in range(3*FPS):
            encoder.stdin.write(end)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')
    print(target, len(frames)+3*FPS, 'frames')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('split', choices=FAMILIES)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--ffmpeg', default='ffmpeg')
    encode(**vars(cli.parse_args()))
