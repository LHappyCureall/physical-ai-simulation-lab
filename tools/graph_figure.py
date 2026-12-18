"""Draw V14's measured stroke, open-loop drift and event-window errors."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

PAPER, INK, SOFT, RULE = '#faf9f3', '#123936', '#45615d', '#cfd9cf'
COLORS = ['#b04014', '#906716', '#00715c', '#724694']
LABELS = ['V13', 'Joint', 'GNN', 'Fusion']
NAMES = ['independent', 'joint', 'gnn', 'repaired']


def plot(root, dest):
    fig = plt.figure(figsize=(15, 9), facecolor=PAPER)
    def label(x, y, text, size=12, color=INK, bold=False, align='left'):
        fig.text(x, y, text, fontsize=size, color=color, weight='bold' if bold else 'normal',
                 va='center', ha=align)
    def line(x, y, end, color=RULE, lw=1):
        fig.add_artist(Line2D([x, end], [y, y], transform=fig.transFigure, color=color, lw=lw))
    def read(key):
        return json.loads((root/'scores'/f'{key}.json').read_text())
    label(.04, .936, 'One sphere, two simultaneous contacts', 26, bold=True)
    label(.96, .936, 'V14    /    ISAAC SIM    /    CONTACT GRAPHS', 11.5, COLORS[0], True, 'right')
    label(.04, .879, 'We measured how an error at impact changes the predicted motion of the entire group.', 14, SOFT)
    line(.04, .842, .96)
    label(.04, .802, 'Franka launch', 16, bold=True)
    label(.453, .802, '240 Hz physics  /  30 Hz camera', 11, SOFT, align='right')
    image = fig.add_axes([.04, .389, .413, .387])
    image.imshow(plt.imread(root/'launch.jpg'))
    image.axis('off')
    arm = read('arm')['methods']
    label(.04, .348, 'One stroke, three ways to forecast', 14, bold=True)
    for x, name, key, color in zip((.04, .181, .32), ('Open loop', '1 Hz RGB-D', '10 Hz RGB-D'),
                                    ('gnn', 'one_hz', 'feedback'), (COLORS[2], '#455991', '#455991')):
        label(x, .297, name, 11.5, SOFT)
        label(x, .244, f"{arm[key]['path_mm']:.2f} mm", 18, color, True)
    label(.04, .184, 'Mean position error across 5.93 s after initialization.', 11.4, SOFT)
    label(.04, .148, 'Image updates enter the model after scoring each prediction.', 10.7, SOFT)

    label(.508, .802, 'How far does the forecast drift?', 16, bold=True)
    label(.96, .802, 'Six spheres  /  96 trials', 11, SOFT, align='right')
    ax = fig.add_axes([.562, .487, .396, .222], facecolor=PAPER)
    time = np.arange(1, 1441)/120
    for j, key in enumerate(NAMES):
        left = .514 + .116*j
        line(left, .754, left+.022, COLORS[j], 2.7)
        label(left+.030, .754, LABELS[j], 11.5, COLORS[j], True)
        curve = read('star')['methods'][key]['curve_mm']
        ax.plot(time, curve, color=COLORS[j], lw=2.15, ls=['-', (0, (3, 3)), '-', '-'][j],
                zorder=5 if j == 1 else 3)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 465)
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.set_xticks(range(0, 13, 2), [f'{t} s' for t in range(0, 13, 2)])
    ax.tick_params(length=0, pad=7, labelsize=10, colors=SOFT)
    ax.spines[:].set_visible(False)
    ax.set_ylabel('Error (mm)', color=SOFT, fontsize=11)
    ax.grid(axis='y', color=RULE)
    label(.508, .392, 'First second after a shared contact', 14, bold=True)
    label(.96, .392, 'Mean error (mm)', 10.5, SOFT, align='right')
    xs = [.73, .797, .864, .933]
    label(.508, .34, 'Eligible trials', 11.5, SOFT)
    for x, title, color in zip(xs, LABELS, COLORS):
        label(x, .34, title, 11, color, True, 'center')
    line(.508, .313, .96)
    for i, (split, title) in enumerate(zip(['test','rapid','star'], ['Four  /  200 ms','Four  /  25 ms','Six  /  200 ms'])):
        y = .28 - .057*i
        r = read(split)
        label(.508, y, f"{title}   ({r['eligible_worlds']})", 11, INK)
        for x, key in zip(xs, NAMES):
            label(x, y, f"{r['methods'][key]['post_mm']:.2f}", 11.5, INK, key=='gnn', 'center')
    line(.04, .11, .96)
    label(.04, .074, 'V13 sums pair responses. Joint solves contacts together. GNN learns corrections. Fusion combines nine GNN predictions and separates overlaps.', 11.2)
    label(.04, .038, 'The right panel uses open-loop forecasts. The two four-sphere sets share launch conditions. Force reversal intervals change after the first 400 ms.', 11, SOFT)
    fig.savefig(dest, dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.root, args.output)
