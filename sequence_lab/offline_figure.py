"""Render the first layout's four static fits and the full paired search ledger."""
from argparse import ArgumentParser
from pathlib import Path

from tools.pose_figure import GREEN, INK, PAPER, RULE, RUST, SOFT, _label, _line
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from .offline import ROOT, read
from .offline_geometry import CELL, KINDS, clearance


def plot(folder):
    data = read(folder/'geometry.json')
    rows = data['cases']
    first = rows[0]
    if len(rows) != 24 or (first['study'], first['split'], first['index']) != ('robot', 'low', 0):
        raise ValueError('Expected the V36 ordinary layouts')
    src = ROOT/'robot/low'
    with np.load(src/'scan.npz') as scan, np.load(src/'full-000.npz') as z:
        layout = [scan[f'cells_{i}'] for i in range(3)]
        origin, goal = z['observed'][0, 1, :2], z['goal']
    colors = [GREEN, '#c46629', '#768ba6']
    labels = ['Fixed', 'Turn only', 'Shift only', 'Turn + shift']
    square = .5*CELL*np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    fig = plt.figure(figsize=(15, 8.6), facecolor=PAPER)
    try:
        _label(fig, .039, .933, 'Can the target fit beside the neighbor?', 24, bold=True)
        _label(fig, .961, .933, 'V37    /    STATIC GEOMETRY', 12, RUST, True, 'right')
        _label(fig, .039, .867, 'Primary layout 000, low friction. Each view shows the widest sampled gap for one neighbor constraint.', 13, SOFT)
        _line(fig, .039, .826, .961)
        for j, (kind, label) in enumerate(zip(KINDS, labels)):
            row = first[kind]
            xy, angles = np.array(row['best_xy_m']), np.array(row['best_yaw_rad'])
            gap = row['best_gap_mm']
            np.testing.assert_allclose(gap, 1000*clearance(xy[None], angles[None], layout)[0])
            center = .155+j*.23
            _label(fig, center, .781, label, 15, INK, True, 'center')
            ax = fig.add_axes([center-.108, .36, .216, .38], aspect='equal')
            ax.set(xlim=(.495, .722), ylim=(-.176, .132))
            ax.axis('off')
            for body, (pos, yaw) in enumerate(zip(xy, angles)):
                c, s = np.cos(yaw), np.sin(yaw)
                for cell in layout[body]:
                    box = (square+cell)@np.array([[c, s], [-s, c]])+pos
                    ax.add_patch(Polygon(box, fc=colors[body], alpha=.85, ec=PAPER, lw=.8))
            for p, radius, marker in [(goal, .01, '+'), (origin, .02, 'x')]:
                ax.add_patch(Circle(p, radius, fill=False, color=INK, ls='--', lw=1.4))
                ax.plot(*p, marker, ms=8, color=INK, mew=1.8)
            _label(fig, center, .323, f'{gap:+.2f} mm  ·  '+('clear' if row['hits'] else 'overlap'),
                   13, GREEN if row['hits'] else RUST, True, 'center')
            mask = [bool(r[kind]['hits']) for r in rows]
            if sum(mask) != data['all'][kind]:
                raise ValueError('Incorrect layout count')
            strip = fig.add_axes([center-.098, .202, .196, .052])
            strip.bar(range(len(mask)), np.ones(len(mask)), width=.8, color=[GREEN if b else RULE for b in mask])
            strip.set(xlim=(-.5, 23.5), ylim=(0, 1))
            strip.axis('off')
            _label(fig, center, .159, f'{sum(mask)} / 24 layouts with a fit', 13, INK, True, 'center')
        _line(fig, .039, .122, .961)
        _label(fig, .039, .082, 'Green target (+ goal, 10 mm). Orange neighbor (× reset, 20 mm). Blue piece fixed.', 11.8, SOFT)
        _label(fig, .039, .04, 'Each bar represents one layout. Green means a gap of at least 0.5 mm in 4,096 samples. No arm movement is simulated here.', 11.8, SOFT)
        fig.savefig(folder/'fit.png', dpi=120)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    plot(cli.parse_args().folder)
