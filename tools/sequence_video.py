"""Compose Isaac studio frames and time-aligned PhysX telemetry into a 15 Hz film."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from pose_lab.audit import read
from pose_lab.geometry import CELL
from sequence_lab.robot import arm_layout

FPS = 15
WIDTH, HEIGHT = 1344, 756
BG, INK, SUB, EDGE = '#0b1421', '#f2f6fa', '#a3bad0', '#294157'
MINT, YELLOW, RED, GREEN = '#62ead4', '#ffda54', '#ff7464', '#58d78f'
FONTS = [('segoeui.ttf', 'DejaVuSans.ttf'), ('seguisb.ttf', 'DejaVuSans-Bold.ttf'),
         ('consola.ttf', 'DejaVuSansMono.ttf')]


@lru_cache(maxsize=32)
def font(size, style):
    for name in FONTS[style]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError('Install Segoe UI + Consolas or DejaVu fonts')


def panel(z, plans, tick, case, replay, finished, study):
    """Draw a diagnostic panel. No simulator state is read by the policy here."""
    frame = Image.new('RGB', (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(frame)

    def label(x, y, message, size=20, color=INK, style=0, anchor='lm'):
        d.text((x, y), message, fill=color, font=font(size, style), anchor=anchor)

    s, ticks, goal = z['state'], z['ticks'], z['goal']
    index = min(np.searchsorted(ticks, tick, side='right')-1, len(ticks)-2)
    completed = ticks[ticks <= tick]
    pos = s[tick, :, :2]
    miss = np.linalg.norm(pos[0]-goal)*1000
    drift = np.linalg.norm(s[completed, 1:, :2]-s[0, 1:, :2], axis=2).max()*1000
    ok = miss <= 10 and drift <= 20
    action = plans[index]
    route = action.get('sequence', {}).get('route', 'probe')
    title = dict(probe='Probe the target', move='Make room by moving the neighbor',
                 detour='Approach the goal from the side', direct='Push toward the goal')[route]
    if finished:
        title = ('Both limits met' if ok else 'Neighbor limit exceeded' if drift > 20
                 else 'Target outside tolerance')
    label(24, 24, 'PHYSICAL AI SIMULATION LAB    /    V38', 16, MINT, 1)
    label(24, 67, 'Franka   /   Planning around a movable obstacle', 32, style=1)
    label(1320, 29, f'ISAAC SIM    /    {study}    /    LOW FRICTION    /    TRIAL {case:03d}', 17, SUB, 2, 'rm')
    label(1320, 67, 'Recorded actions replayed in simulation' if replay else 'Closed-loop simulation',
          19, INK, 0, 'rm')
    d.rectangle([1000, 100, 1320, 639], fill='#121f30')
    label(1018, 124, 'TOP VIEW', 16, SUB, 1)
    label(1302, 124, 'PhysX', 16, SUB, 2, 'rm')

    def xy(world):
        return (np.asarray(world)-[.54, 0.])*[852, -852]+[1160, 291]

    def circle(point, radius, color, thickness=2):
        x, y = point
        d.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=thickness)

    for line in np.arange(-3, 4)*.05:
        x, y = xy([.54+line, line])
        d.line((x, 150, x, 434), fill=EDGE)
        d.line((1014, y, 1306, y), fill=EDGE)
    for p in s[0, 1:, :2]:
        circle(xy(p), .020*852, SUB, 1)
    cells = np.array([[-1,-1], [1,-1], [1,1], [-1,1]])*(CELL/2)
    for row, shape, color in zip(s[tick], arm_layout('low'), (YELLOW, RED, GREEN)):
        axes = Rotation.from_quat(row[3:7]).as_matrix()[:2, :2]
        for tile in shape:
            corners = xy(row[:2]+(tile+cells)@axes.T)
            d.polygon(list(map(tuple, corners)), fill=color)
        circle(xy(row[:2]), 2.5, BG)
    track = xy(s[:tick+1:4, 0, :2])
    if len(track) > 1:
        d.line(list(map(tuple, track)), fill=YELLOW, width=2)
    circle(xy(goal), .010*852, INK)
    circle(xy(goal), 1.5, INK)
    cmd = z['actions'][index]
    if not finished:
        a, b = xy(cmd[:2]), xy(cmd[2:4])
        d.line([tuple(a), tuple(b)], fill=MINT, width=3)
        circle(b, 4, MINT, 3)
    label(1018, 456, 'Target', 16, YELLOW, 1)
    label(1084, 456, 'Goal', 16, INK, 1)
    label(1137, 456, 'Paddle path', 16, MINT, 1)
    d.line((1018, 479, 1302, 479), fill=EDGE)
    label(1018, 507, 'Target error', 20, INK, 1)
    label(1302, 507, f'{miss:5.1f} mm', 23, MINT if miss <= 10 else INK, 2, 'rm')
    label(1018, 536, 'Final limit  10 mm', 17, SUB)
    label(1018, 578, 'Max drift', 20, INK, 1)
    label(1302, 578, f'{drift:5.1f} mm', 23, MINT if drift <= 20 else RED, 2, 'rm')
    label(1018, 607, 'All push endpoints  /  20 mm', 17, SUB)
    label(24, 681, 'RESULT' if finished else f'PUSH  {index+1} / {len(ticks)-1}', 20, SUB, 2)
    label(182, 681, title, 25, MINT if not finished or ok else RED, 1)
    runtime = f"Original plan   {action['planning_ms']:.1f} ms"
    label(1320, 681, runtime, 20, SUB, 2, 'rm')
    d.rectangle([24, 720, 1320, 726], fill=EDGE)
    d.rectangle([24, 720, 24+1296*tick/ticks[-1], 726], fill=MINT)
    for end in ticks[1:-1]:
        x = 24+1296*end/ticks[-1]
        d.rectangle([x-2, 717, x+2, 729], fill=BG)
    return frame


def render(folder, records, case, output, replay):
    stem = records/f'sequence-{case:03d}'
    study = 'EXTENDED' if records.parent.name == 'extended' else 'PRIMARY'
    plans = read(stem.with_suffix('.json'))['plans']
    with np.load(folder/'film.npz' if replay else stem.with_suffix('.npz')) as f:
        z = dict(f)
    with np.load(stem.with_suffix('.npz')) as recorded:
        np.testing.assert_array_equal(z['actions'], recorded['actions'])
        np.testing.assert_allclose(z['goal'], recorded['goal'], atol=1.e-7)
    ticks = z['studio_ticks']
    images = list((folder/'frames').glob('*.jpg'))
    if not len(ticks) or len(images) != len(ticks) or not np.all(np.diff(ticks) == z['hz']//FPS):
        raise ValueError('Mismatched film and simulation clock')
    with tempfile.TemporaryDirectory() as directory:
        for i in range(len(ticks)+2*FPS):
            done = i >= len(ticks)
            tick = int(z['ticks'][-1] if done else ticks[i])
            screen = panel(z, plans, tick, case, replay, done, study)
            screen.save(Path(directory)/f'{i:05d}.png', compress_level=1)
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', str(FPS),
                        '-i', str(Path(directory)/'%05d.png'), '-framerate', str(FPS),
                        '-i', str(folder/'frames/%05d.jpg'), '-filter_complex',
                        '[1:v]scale=960:540[studio];[0:v][studio]overlay=24:100:repeatlast=1',
                        '-c:v', 'libx264', '-threads', '2', '-crf', '16', '-pix_fmt', 'yuv420p',
                        '-an', '-movflags', '+faststart', str(output)], check=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('live', type=Path, help='Primary low cohort containing frames/')
    cli.add_argument('film', type=Path, help='Studio replay of primary low case 004')
    cli.add_argument('--extended', type=Path, help='Low-friction five-push capture with frames/')
    args = cli.parse_args()
    records = args.root/'robot/low'
    render(args.film, records, 4, args.root/'make-room.mp4', True)
    render(args.live, records, 0, args.root/'detour.mp4', False)
    if args.extended:
        render(args.extended, args.root/'extended/low', 0, args.root/'five-push.mp4', False)
