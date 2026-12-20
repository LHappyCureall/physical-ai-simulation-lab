"""Compose an uncut V42 studio trial with its RGB-D frames and matched V38 trace."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from pose_lab.audit import read
from tools.sequence_video import font, BG, INK, SUB, EDGE, MINT, RED, YELLOW

FPS = 15
SIZE = (1600, 900)
PANEL = '#122337'
BASE = '#98acde'
TITLE = {'probe': 'Probe the target', 'move': 'Move the obstacle',
         'direct': 'Advance the target', 'detour': 'Take a detour', 'finish': 'Correct the final position'}


def signals(z):
    positions = z['state'][:, :, :2].astype(float)
    goal = z['goal']
    miss = 1000*np.linalg.norm(positions[:, 0]-goal, axis=1)
    drift = 1000*np.linalg.norm(positions[:, 1:]-positions[:1, 1:], axis=2).max(1)
    axis = goal-positions[0, 0]
    lateral = 1000*abs((positions[:, 0]-goal)@np.array([-axis[1], axis[0]]))/np.linalg.norm(axis)
    return miss, np.maximum.accumulate(drift), lateral


def sensor(z, tick):
    """Show the most recent acquired RGB frame. Never interpolate a camera observation."""
    i = np.searchsorted(z['ticks'], tick, side='right')-1
    j = np.searchsorted(z['servo_ticks'], tick, side='right')-1
    if j >= 0 and z['servo_ticks'][j] > z['ticks'][i]:
        offset = 1000*np.linalg.norm(z['servo_delta'][j])
        visible = np.isfinite(z['servo_pose'][j, 0]).all()
        msg = f'XY request   {offset:.2f} mm' if visible else 'Target occluded'
        return z['servo_rgb'][j], z['servo_ticks'][j], msg, True
    return z['rgb'][i], z['ticks'][i], 'At rest', False


def series(d, x, y, w, h, values, last, maximum, scale, color):
    t = np.arange(min(last+1, len(values)))
    seg = np.stack((x+t*w/maximum, y+h*(1.-np.minimum(1., values[t]/scale))), axis=1)
    if len(t) > 1:
        d.line(list(map(tuple, seg)), fill=color, width=3)
    a, b = seg[-1]
    d.ellipse((a-4, b-4, a+4, b+4), fill=color)


def frame(studio, z, plans, curves, split, tick, done, *, version='V42', baseline='V38',
          heading='Precision pushing with RGB-D feedback', inset=None, detail=None, group_label=None):
    image = Image.new('RGB', SIZE, BG)
    d = ImageDraw.Draw(image)

    def label(x, y, message, size=20, color=INK, style=0, anchor='lm'):
        d.text((x, y), message, fill=color, font=font(size, style), anchor=anchor)

    ticks = z['ticks']
    i = min(np.searchsorted(ticks, tick, side='right')-1, len(ticks)-2)
    p = plans[i]
    trace = p.get('horizon', {})
    stage = 'finish' if trace.get('stage') == 'finish' else trace.get('route', 'probe')
    a, b = curves
    dist, peak, side = (r[tick] for r in a)
    ok = dist <= 10 and peak <= 20
    title = 'Joint success' if ok else ('Displacement exceeded' if peak > 20 else 'Outside goal')
    label(36, 29, f'PHYSICAL AI SIMULATION LAB     /     {version}', 18, MINT, 1)
    label(36, 76, f'Franka   /   {heading}', 36, INK, 1)
    group = group_label or f'{split.upper()} FRICTION'
    label(1564, 32, f'ISAAC SIM    /    {group}    /    PAIR 000', 19, SUB, 2, 'rm')
    label(1564, 77, 'Measured motion    ·    240 Hz physics', 21, INK, 0, 'rm')
    image.paste(studio, (36, 116))
    if inset:
        inset(image, z, p, i, tick, done)
    d.rounded_rectangle((1016, 116, 1564, 656), 13, fill=PANEL)
    rgb, camera_t, msg, during = sensor(z, tick)
    label(1038, 145, 'LATEST RGB-D OBSERVATION', 17, SUB, 1)
    label(1542, 145, f'{camera_t/240:.2f} s', 18, MINT if during else SUB, 2, 'rm')
    image.paste(Image.fromarray(rgb).resize((504, 284), Image.Resampling.LANCZOS), (1038, 169))
    cadence = p.get('requested_hz', 15)
    label(1038, 480, f'{cadence:g} Hz in contact' if during else 'Overhead camera', 19, SUB)
    label(1542, 480, msg, 19, MINT if during else INK, 2, 'rm')
    d.line((1038, 508, 1542, 508), fill=EDGE)
    for n, (name, value, color) in enumerate([
            ('Target error    /    10 mm goal', dist, MINT if dist <= 10 else INK),
            ('Lateral error', side, INK),
            ('Peak drift    /    20 mm limit', peak, MINT if peak <= 20 else RED)]):
        label(1038, 537+44*n, name, 20)
        label(1542, 537+44*n, f'{value:.2f} mm', 23, color, 2, 'rm')

    label(36, 694, 'DISTANCE TO GOAL    /    mm', 18, SUB, 1)
    label(500, 694, f'{baseline}   baseline', 19, BASE, 1)
    label(695, 694, f'{version}   feedback', 19, MINT, 1)
    label(996, 694, f'{tick/240:.2f} s', 20, INK, 2, 'rm')
    scale, length = 170., max(len(a[0]), len(b[0]))-1
    for v in (150, 100, 50, 10):
        y = 865-137*v/scale
        label(76, y, str(v), 16, SUB, 2, 'rm')
        d.line((92, y, 995, y), fill=EDGE if v > 10 else YELLOW)
    for t in ticks[1:-1]:
        x = 92+903*t/length
        d.line((x, 728, x, 864), fill=EDGE)
    for track, color in ((b[0], BASE), (a[0], MINT)):
        series(d, 92, 728, 903, 137, track, length if done else tick, length, scale, color)
    if done:
        label(1038, 699, 'FINAL RESULT    /    SAME LAYOUT', 18, SUB, 1)
        label(1038, 746, title, 32, MINT if ok else RED, 1)
        for j, (name, track, color) in enumerate(((baseline, b, BASE), (version, a, MINT))):
            label(1038, 803+j*40, name, 20, color, 1)
            label(1542, 803+j*40, f'{track[0][-1]:.2f} mm error   /   {track[1][-1]:.2f} mm peak',
                  19, INK, 2, 'rm')
    else:
        label(1038, 699, f'PUSH {i+1}    /    5 AVAILABLE', 18, SUB, 1)
        action = TITLE[stage]
        if inset and trace.get('route') == 'detour':
            action = TITLE['detour']
        label(1038, 746, action, 31, INK, 1)
        label(1038, 803, f"Plan   {p['planning_ms']:.1f} ms", 21, MINT, 2)
        label(1542, 803, f"Queue   {len(p['commands'])}", 21, INK, 2, 'rm')
        variants = trace.get('counterfactuals', 0)
        note = (f'{variants} additional fine adjustments tested' if variants else
                'Check five material hypotheses' if trace else 'Estimate mass and friction')
        if inset and trace:
            note = f"Search depth  {trace['h']}    /    Predicted peak  {trace['peak_mm']:.1f} mm"
        label(1038, 845, detail(p) if detail else note, 19, SUB)
    return image


def render(root, capture, split, *, preview_index=None, **options):
    src = root/'paired'/split
    plans = read(src/'full-000.json')['plans']
    with np.load(src/'full-000.npz') as source:
        z = dict(source)
    with np.load(src/(options.get('baseline', 'V38').lower()+'-000.npz')) as other:
        np.testing.assert_array_equal(other['initial'], z['initial'])
        np.testing.assert_array_equal(other['goal'], z['goal'])
        curves = signals(z), signals(other)
    frames = sorted((capture/'frames').glob('*.jpg'))
    ticks = z['studio_ticks']
    if (not len(ticks) or len(frames) != len(ticks) or
            not np.array_equal(ticks, np.arange(0, len(z['state']), int(z['hz'])//FPS))):
        raise ValueError('Invalid studio clock')
    args = ['ffmpeg', '-y', '-loglevel','error', '-f','rawvideo','-pix_fmt','rgb24',
            '-s','1600x900','-r',str(FPS),'-i','-', '-an','-c:v','libx264','-threads','2',
            '-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(root/f'{split}-pair.mp4')]
    preview = z['servo_ticks'][-1] if len(z['servo_ticks']) else ticks[len(ticks)//2]
    if preview_index is not None:
        preview = int(z['ticks'][preview_index]+.58*np.diff(z['ticks'])[preview_index])
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for i, (t, jpg) in enumerate(zip(ticks, frames)):
            with Image.open(jpg) as source:
                studio = source.convert('RGB')
            if studio.size != (960, 540):
                raise ValueError('Unexpected camera resolution')
            panel = frame(studio, z, plans, curves, split, t, False, **options)
            if i == np.searchsorted(ticks, preview):
                panel.save(root/f'{split}-pair.png')
            encoder.stdin.write(panel.tobytes())
        last = len(z['state'])-1 if options.get('detail') else ticks[-1]
        final = frame(studio, z, plans, curves, split, last, True, **options).tobytes()
        for _ in range(3*FPS):
            encoder.stdin.write(final)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('capture', type=Path, help='Directory containing the synchronized studio frames')
    cli.add_argument('split', choices=('low','high'))
    args = cli.parse_args()
    render(args.root, args.capture, args.split)
