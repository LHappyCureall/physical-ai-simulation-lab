"""Render synchronized V40 telemetry beside unmodified live Isaac Sim studio frames."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from pose_lab.audit import read
from pose_lab.geometry import CELL
from horizon_lab.robot import arm_layout
from tools.sequence_video import BG, INK, SUB, EDGE, MINT, YELLOW, RED, GREEN, font

FPS = 15
STUDIES = {'holdout': 'make-room', 'paired': 'detour'}
COLORS = (YELLOW, RED, GREEN)
NAMES = {'probe': 'Probe the target', 'move': 'Move the red obstacle',
         'direct': 'Push toward the goal', 'detour': 'Approach around the obstacle'}


def telemetry(z, plans, study, tick, done):
    ui = Image.new('RGB', (1536, 864), BG)
    d = ImageDraw.Draw(ui)

    def text(x, y, s, size=21, color=INK, style=0, anchor='lm'):
        d.text((x, y), s, font=font(size, style), fill=color, anchor=anchor)

    ticks = z['ticks']
    state = z['state'][:, :, :7].astype(float)
    i = min(np.searchsorted(ticks, tick, side='right')-1, len(ticks)-2)
    p = plans[i]
    seq = p.get('horizon', {})
    goal = z['goal']
    dist = 1000*np.linalg.norm(state[tick, 0, :2]-goal)
    drift = 1000*np.linalg.norm(state[:, 1:, :2]-state[0, 1:, :2], axis=-1).max(1)
    peak = drift[:tick+1].max()
    success = dist <= 10 and peak <= 20
    text(32, 27, 'PHYSICAL AI SIMULATION LAB    /    V40', 18, MINT, 1)
    text(32, 73, 'Franka   /   Planning under a 20 mm drift limit', 36, style=1)
    text(1504, 31, f'ISAAC SIM    /    {study.upper()}    /    LOW 000', 19, SUB, 2, 'rm')
    text(1504, 75, 'Live trial    ·    RGB-D feedback after each push', 21, INK, 0, 'rm')
    d.rounded_rectangle([1016, 112, 1504, 651], 12, fill='#111f31')
    text(1040, 139, 'MEASURED POSE', 17, SUB, 1)
    text(1479, 139, 'Top view', 18, SUB, 0, 'rm')

    def xy(world):
        return (np.asarray(world)-[.54, 0.])*[1050, -1050]+[1260, 330]

    def ring(p, radius, color, width=2):
        x, y = p
        d.ellipse([x-radius, y-radius, x+radius, y+radius], outline=color, width=width)

    for k in np.arange(-4, 5)*.05:
        x, y = xy([.54+k, k])
        d.line([x, 165, x, 499], fill=EDGE)
        if 165 < y < 499:
            d.line([1044, y, 1476, y], fill=EDGE)
    for start in state[0, 1:, :2]:
        ring(xy(start), .020*1050, SUB, 1)
    box = .5*CELL*np.array([[-1,-1], [1,-1], [1,1], [-1,1]])
    for piece, shape, color in zip(state[tick], arm_layout('low'), COLORS):
        rot = Rotation.from_quat(piece[3:]).as_matrix()[:2, :2]
        for tile in shape:
            corners = xy(piece[:2]+(tile+box)@rot.T)
            d.polygon(list(map(tuple, corners)), fill=color)
        ring(xy(piece[:2]), 3, BG, 3)
    ring(xy(goal), .010*1050, INK)
    ring(xy(goal), 1.5, INK)
    track = xy(state[:tick+1:3, 0, :2])
    if len(track) > 1:
        d.line(list(map(tuple, track)), fill=YELLOW, width=2)
    if not done:
        for j, cmd in reversed(list(enumerate(p['commands']))):
            a, b = xy(cmd[:2]), xy(cmd[2:4])
            if j:
                for t in np.arange(0,.95,.16):
                    d.line((tuple(a+t*(b-a)), tuple(a+(t+.09)*(b-a))), fill=SUB, width=2)
            else:
                d.line((tuple(a), tuple(b)), fill=MINT, width=4)
                ring(b, 4, MINT, 3)
    text(1042, 520, 'Goal', 17, INK, 1)
    text(1110, 520, 'Current push', 17, MINT, 1)
    text(1250, 520, 'Proposed next pushes', 17, SUB, 1)
    d.line((1041, 545, 1480, 545), fill=EDGE)
    text(1042, 574, 'Target miss   /   limit 10 mm', 20)
    text(1480, 574, f'{dist:.2f} mm', 24, MINT if dist <= 10 else INK, 2, 'rm')
    text(1042, 618, 'Peak drift   /   limit 20 mm', 20)
    text(1480, 618, f'{peak:.2f} mm', 24, MINT if peak <= 20 else RED, 2, 'rm')

    # Draw the complete physical history up to this frame, at 240 Hz.
    text(32, 684, 'NEIGHBOR DRIFT   /   240 Hz', 17, SUB, 1)
    text(992, 684, f'{tick/int(z["hz"]):.2f} s', 20, SUB, 2, 'rm')
    def xcoord(t):
        return 89+903*t/ticks[-1]
    for level in (0, 10, 20):
        y = 829-5.1*level
        text(64, y, str(level), 17, SUB, 2, 'rm')
        d.line((89, y, 992, y), fill=RED if level == 20 else EDGE, width=2)
    for t in ticks[1:-1]:
        x = xcoord(t)
        d.line((x, 713, x, 830), fill=EDGE)
    if tick:
        d.line(list(zip(xcoord(np.arange(tick+1)), 829-5.1*drift[:tick+1])), fill=MINT, width=3)
    if done:
        title = 'Both limits met' if success else ('Target missed' if dist > 10 else 'Drift limit exceeded')
        text(1040, 693, 'FINAL RESULT', 18, SUB, 1)
        text(1040, 739, title, 27, MINT if success else RED, 1)
        text(1040, 786, f'{len(ticks)-1} pushes including the probe', 21)
        text(1040, 820, 'Peak measured over all physics ticks', 18, SUB)
    else:
        text(1040, 693, f'PUSH  {i+1}   /   5 AVAILABLE', 18, SUB, 1)
        text(1040, 739, NAMES[seq.get('route', 'probe')], 25, style=1)
        text(1040, 786, f"Plan   {p['planning_ms']:.1f} ms", 20, MINT, 2)
        text(1480, 786, f"Queue   {len(p['commands'])}", 20, INK, 2, 'rm')
        note = (f"Next-push breach estimate   {100*seq['risk']:.1f}%" if seq
                else 'Update the material estimate')
        text(1040, 820, note, 18, SUB)
    return ui


def render(root, folder, study):
    stem = root/study/'low/full-000'
    plans = read(stem.with_suffix('.json'))['plans']
    with np.load(stem.with_suffix('.npz')) as src:
        z = dict(src)
    frames = folder/'frames'
    ticks = z['studio_ticks']
    if (not len(ticks) or len(ticks) != len(list(frames.glob('*.jpg')))
            or not np.array_equal(ticks, np.arange(0, len(z['state']), int(z['hz'])//FPS))):
        raise ValueError('Missing frames or incompatible camera clock')
    with tempfile.TemporaryDirectory() as temp:
        for i in range(len(ticks)+FPS*2):
            done = i >= len(ticks)
            t = int(z['ticks'][-1] if done else ticks[i])
            telemetry(z, plans, study, t, done).save(Path(temp)/f'{i:05d}.png', compress_level=1)
        movie = root/(STUDIES[study]+'.mp4')
        subprocess.run(['ffmpeg','-loglevel','error','-y','-framerate',str(FPS),
                        '-i',str(Path(temp)/'%05d.png'),'-framerate',str(FPS),
                        '-i',str(frames/'%05d.jpg'),'-filter_complex',
                        '[1:v]scale=960:540[studio];[0:v][studio]overlay=32:112:repeatlast=1',
                        '-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-threads','2',
                        '-movflags','+faststart',str(movie)], check=True)
        if study == 'holdout':
            subprocess.run(['ffmpeg','-loglevel','error','-y','-ss','3.7','-i',str(movie),
                            '-frames:v','1',str(root/'demo.png')], check=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('capture', type=Path, help='Recording folder with frames/')
    cli.add_argument('study', choices=list(STUDIES))
    args = cli.parse_args()
    render(args.root, args.capture, args.study)
