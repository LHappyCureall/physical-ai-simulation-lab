"""Overlay the first matched trial in each V46 cohort with a plan and contact trace."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.refine_video import render
from tools.sequence_video import font, MINT, BG, RED, INK, YELLOW, SUB, EDGE


def plan_map(image, z, p, index, tick, done):
    """A separate, post-hoc world XY view. Rings mark the goal and neighbor limits."""
    view = Image.new('RGB', (460, 500), BG)
    d = ImageDraw.Draw(view)
    center = np.array([.544, -.020])
    scale = 1290.

    def xy(a):
        return tuple((np.asarray(a)[:2]-center)*[scale, -scale]+[230, 246])

    def ring(c, r, color, width=3, fill=None):
        x, y = c
        d.ellipse((x-r, y-r, x+r, y+r), outline=color, fill=fill, width=width)

    def text(x, y, label, color):
        d.text((x, y), label, font=font(27, 1), anchor='lm', fill=color)

    text(22, 36, 'XY   /   BODY CENTERS', INK)
    for j in range(5):
        t = 76+j*85
        d.line((60, t, 400, t), fill=EDGE, width=2)
        d.line((t-16, 76, t-16, 416), fill=EDGE, width=2)
    ring(xy(z['goal']), scale*.010, INK, 4)
    for body in [1, 2]:
        ring(xy(z['state'][0, body]), scale*.020, SUB)
    if index and not done:
        expected = [xy(z['observed'][index, 0])]+[xy(q[0]) for q in p['predicted']]
        d.line(expected, fill=YELLOW, width=4)
        for pt in expected[1:]:
            ring(pt, 8, YELLOW, 4)
    for body, color in enumerate([MINT, RED, '#85aaff']):
        trace = [xy(u) for u in z['state'][:tick+1:4, body]]
        pt = xy(z['state'][tick, body])
        d.line(trace+[pt], fill=color, width=5)
        ring(pt, 10, color, fill=color)
    text(20, 458, 'Target', MINT)
    text(157, 458, 'Goal', INK)
    if index and not done:
        text(276, 458, 'Forecast', YELLOW)
    image.paste(view.resize((230, 250), Image.Resampling.LANCZOS), (750, 132))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('capture', type=Path)
    cli.add_argument('split', choices=('low', 'high'))
    args = cli.parse_args()
    render(args.root, args.capture, args.split, version='V46', inset=plan_map,
           heading='Planning a route around movable obstacles', preview_index=2)
