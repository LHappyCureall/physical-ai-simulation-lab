"""Compose a V132 paired Franka film from synchronized studio, RGB-D and servo logs."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from focus_lab.robot import FAMILIES
from focus_lab.score_trace import fingerprint, load, reconstruct
from pose_lab.audit import read
from tools.descent_video import BODIES, HZ, STAGES, approach, camera, check
from tools.passage_video import plan_map
from tools.refine_video import BASE, FPS, PANEL, SIZE, series, signals
from tools.sequence_video import BG, EDGE, INK, MINT, RED, SUB, YELLOW, font
from unified_lab.arm_score import _scan


def latest(ticks, tick):
    return int(np.searchsorted(ticks, tick, side='right'))-1


def correction(z, t):
    """Resolve the last requested XY offset in the current stroke's local frame."""
    k, j = latest(z['ticks'], t), latest(z['servo_ticks'], t)
    if (j < 0 or k < 1 or k >= len(z['actions']) or z['servo_ticks'][j] < z['ticks'][k]
            or t >= len(z['phase']) or z['phase'][t] not in (2, 3)):
        return None
    cmd = z['actions'][k]
    axis = cmd[2:4]-cmd[:2]
    u, v = axis/np.linalg.norm(axis)
    return 1000.*np.array([[u, v], [-v, u]])@z['servo_delta'][j]


def poster(z, events):
    """Prefer a sampled push showing both active recovery and a servo request."""
    def rank(t):
        delta = correction(z, t)
        j = latest(z['aux_ticks'], t)
        if delta is None or j < 0:
            return (0,)
        tick = z['aux_ticks'][j]
        gained = events[tick]['gained'] if t-tick < HZ//FPS else 0
        return (1, z['phase'][t] == 2, gained > 0, np.linalg.norm(delta), gained)
    clock = z['studio_ticks']
    i = max(range(len(clock)), key=lambda j:rank(clock[j]))
    if i:
        return i
    fallback = z['pre_ticks'][0] if len(z['pre_ticks']) else clock[len(clock)//2]
    return min(int(np.searchsorted(clock, fallback)), len(clock)-1)


def chart(draw, text, curves, ticks, t, done):
    current, baseline = curves
    text(36, 698, 'DISTANCE TO GOAL    /    mm', 18, SUB, 1)
    text(393, 698, 'V128    baseline', 18, BASE, 1)
    text(595, 698, 'V132    active vision', 18, MINT, 1)
    text(996, 698, f'V132   {t/HZ:.2f} s', 20, INK, 2, 'rm')
    length = max(len(current[0]), len(baseline[0]))-1
    scale = max(170., current[0].max(), baseline[0].max())
    for level in (150, 100, 50, 10):
        y = 865-137*level/scale
        text(76, y, str(level), 16, SUB, 2, 'rm')
        draw.line((92, y, 995, y), fill=EDGE if level > 10 else YELLOW)
    for mark in ticks[1:-1]:
        x = 92+903*mark/length
        draw.line((x, 728, x, 864), fill=EDGE)
    for data, color in ((baseline, BASE), (current, MINT)):
        series(draw, 92, 728, 903, 137, data[0], length if done else t, length, scale, color)


def cameras(image, draw, text, z, events, t):
    draw.rounded_rectangle((1016, 116, 1564, 656), 13, fill=PANEL)
    rgb, stamp, kind, _ = camera(z, t)
    record = events.get(stamp)
    servo = kind == 'Visual feedback'
    text(1038, 143, 'OVERHEAD RGB-D', 17, SUB, 1)
    text(1542, 143, f'{stamp/HZ:.2f} s', 18, MINT, 2, 'rm')
    image.paste(Image.fromarray(rgb).resize((320, 180), Image.Resampling.LANCZOS), (1038, 164))
    text(1377, 190, 'Servo mask' if servo else kind, 18, INK, 1)
    if record:
        poses = record['primary']
    else:
        poses = int(np.isfinite(z['observed'][latest(z['ticks'], stamp)]).all(axis=1).sum())
    text(1377, 245, 'Pose count', 17, SUB)
    text(1377, 293, f'{poses} / 3', 30, MINT if poses == 3 else YELLOW, 2)
    text(1038, 373, 'LAST SIDE VIEW', 17, SUB, 1)
    j = latest(z['aux_ticks'], t)
    if j < 0:
        draw.rounded_rectangle((1038, 394, 1542, 593), 8, fill=BG)
        text(1290, 474, 'No side view requested yet', 21, INK, 1, 'mm')
        text(1290, 514, 'Requested when an overhead pose is missing', 18, SUB, 0, 'mm')
    else:
        tick = z['aux_ticks'][j]
        r = events[tick]
        text(1542, 373, f'{tick/HZ:.2f} s', 18, MINT if tick == stamp else SUB, 2, 'rm')
        side = Image.fromarray(z['aux_rgb'][j]).resize((320, 200), Image.Resampling.LANCZOS)
        image.paste(side, (1038, 394))
        text(1377, 420, 'Servo mask' if tick in z['servo_ticks'] else 'Descent check', 18, INK, 1)
        text(1377, 465, 'Before / fused', 17, SUB)
        text(1377, 506, f"{r['primary']} → {r['valid']}", 29, MINT if r['gained'] else SUB, 2)
        text(1377, 562, f'Request {j+1:02d}', 17, SUB, 1)
    draw.line((1038, 610, 1542, 610), fill=EDGE)
    n = j+1
    gained = sum(events[a]['gained'] for a in z['aux_ticks'][:n])
    text(1038, 632, 'Recovered pose observations', 18, INK)
    text(1542, 632, str(gained), 21, MINT, 2, 'rm')


def frame(studio, z, plans, curves, events, split, t, done=False):
    image = Image.new('RGB', SIZE, BG)
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=19, color=INK, style=0, anchor='lm'):
        draw.text((x, y), s, font=font(size, style), anchor=anchor, fill=color)

    k = min(latest(z['ticks'], t), len(plans)-1)
    plan = plans[k]
    pick, stage, last = approach(plan, t)
    group = split.upper()+(' LANE' if split in ('west', 'east') else ' FRICTION')
    text(36, 29, 'PHYSICAL AI SIMULATION LAB     /     V132', 18, MINT, 1)
    text(36, 76, 'Franka   /   Active RGB-D and fine pushing', 36, INK, 1)
    text(1564, 32, f'ISAAC SIM    /    {group}    /    PAIR 000', 19, SUB, 2, 'rm')
    text(1564, 77, 'Shared first push    ·    240 Hz physics', 21, INK, 0, 'rm')
    image.paste(studio, (36, 116))
    candidate = plan['horizon']['finalists'][pick] if pick is not None else None
    proposal = dict(predicted=candidate['path']) if candidate else plan
    plan_map(image, z, proposal, k, t, done or candidate is None)
    dist, peak = curves[0][0][t], curves[0][1][t]
    draw.rounded_rectangle((750, 394, 980, 482), 9, fill=BG)
    text(765, 417, 'Goal error', 17, SUB, 1)
    text(966, 417, f'{dist:.2f} mm', 21, MINT if dist <= 10 else INK, 2, 'rm')
    text(765, 458, 'Peak drift', 17, SUB, 1)
    text(966, 458, f'{peak:.2f} mm', 21, MINT if peak <= 20 else RED, 2, 'rm')
    cameras(image, draw, text, z, events, t)
    chart(draw, text, curves, z['ticks'], t, done)
    if done:
        ok = dist <= 10 and peak <= 20
        title = 'Joint success' if ok else ('Drift limit exceeded' if peak > 20 else 'Outside goal')
        text(1038, 698, 'FINAL    /    10 mm GOAL    /    20 mm DRIFT LIMIT', 17, SUB, 1)
        text(1038, 746, title, 32, MINT if ok else RED, 1)
        for j, (name, a, color) in enumerate((('V128', curves[1], BASE), ('V132', curves[0], MINT))):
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
            risk = plan['descent128']['rows'][pick]
            p = risk['prob']
            probability = '<0.1%' if 0. < p < .001 else f'{p:.1%}'
            text(1542, 698, f'P(angle error > 30°) {probability}', 17, SUB, 0, 'rm')
            if 'learn130' in candidate:
                info = f"Policy fee {candidate['learn130']['update_m']*1000.:+.2f} mm"
            else:
                info = f"Sweep gap {min(risk['gap_mm']):.2f} mm"
            text(1542, 746, info, 18, MINT, 2, 'rm')
        text(1038, 746, phase, 30, INK, 1)
        delta = correction(z, t)
        if delta is not None:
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
    baseline, _ = load(folder/'v128-000', (split, 0, 'v128'))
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
    still = poster(z, events)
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
