"""Render the V15 paired robot executions and matched pose forecast curves."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

PAPER, INK, SOFT, RULE = '#faf9f3', '#123936', '#45615d', '#cfd9cf'
RUST, GREEN, PURPLE = '#ae421b', '#00715c', '#684a91'
METHODS = (
    ('open', 'Open loop', RUST, '-'),
    ('optical', 'Tagged RGB-D', GREEN, '-'),
    ('reset', 'Exact state', PURPLE, (0, (2.4, 2.1))),
)


def _label(fig, x, y, text, size=12, color=INK, bold=False, align='left'):
    fig.text(x, y, text, fontsize=size, color=color, weight='bold' if bold else 'normal',
             va='center', ha=align)


def _line(fig, x, y, end, color=RULE, width=1, style='-'):
    fig.add_artist(Line2D([x, end], [y, y], transform=fig.transFigure, color=color,
                          lw=width, ls=style, solid_capstyle='round'))


def _axes(fig, bounds):
    ax = fig.add_axes(bounds, facecolor=PAPER)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=RULE, lw=.9)
    ax.tick_params(length=0, pad=6, labelsize=11, colors=SOFT)
    return ax


def _robot(fig, image, robot):
    cases = robot['cases']
    if len(cases) != 12:
        raise ValueError('Expected twelve paired layouts')
    left, right = .036, .433
    _label(fig, left, .853, 'Franka pushes', 17, bold=True)
    _label(fig, right, .853, '12 paired layouts', 12, SOFT, align='right')
    _label(fig, left, .813, 'A separate learned model plans up to three pushes from untagged RGB-D.', 11.6, SOFT)
    photo = fig.add_axes([left, .454, right-left, .337])
    photo.imshow(image)
    photo.axis('off')

    ax = _axes(fig, [.093, .213, .34, .164])
    idx = np.arange(len(cases))
    for x, key, name, color, shift in (
            (left, 'open', 'Plan once', RUST, -.19),
            (.249, 'closed', 'Replan', GREEN, .19)):
        final = np.array([case[key]['final_mm'] for case in cases], float)
        if not np.isfinite(final).all() or final.min() < 0:
            raise ValueError('Expected finite nonnegative robot distances')
        ax.bar(idx+shift, final, .35, color=color)
        fig.add_artist(Rectangle((x, .409), .009, .014, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none'))
        _label(fig, x+.016, .416, f'{name}   {final.mean():.2f} mm', 12.3, color, bold=True)
    ax.set_xticks(idx, [f"{case['case']:02d}" for case in cases])
    ax.set_xlim(-.55, len(idx)-.45)
    ax.margins(y=.09)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_ylabel('Final miss (mm)', color=INK, fontsize=12, labelpad=5)

    paired = robot['paired']
    lo, hi = paired['ci95_mm']
    tally = '   ·   '.join(f"{paired[k]} {singular if paired[k] == 1 else k}"
                           for k, singular in [('wins', 'win'), ('losses', 'loss'), ('ties', 'tie')])
    _label(fig, left, .143, 'Replanning', 12, bold=True)
    _label(fig, right, .143, tally, 12, align='right')
    _label(fig, left, .105, f"Mean gain   {paired['improvement_mm']:+.2f} mm", 12, bold=True)
    _label(fig, right, .105, f'95% CI   [{lo:.2f}, {hi:.2f}] mm', 11.5, SOFT, align='right')


def _tumbling(fig, cameras):
    if any(c['worlds'] != 8 for c in cameras):
        raise ValueError('Expected eight camera trials per split')
    left = .471
    _label(fig, left, .853, '3D pose forecasts', 17, bold=True)
    _label(fig, .964, .853, 'Six seconds   /   10 Hz', 12, SOFT, align='right')
    for x, (_, label, color, style) in zip((left, .624, .815), METHODS):
        _line(fig, x, .811, x+.025, color, 2.8, style)
        _label(fig, x+.033, .811, label, 12, color, bold=True)
    centers = (.620, .861)
    for x, title in zip(centers, ('Standard', 'Higher spin and lift')):
        _label(fig, x, .754, title, 13.1, bold=True, align='center')
    time = np.arange(1, 61)/10.
    for metric, ylabel, bottom, unit in (
            ('xyz_mm', 'Position error (mm)', .512, ' mm'),
            ('angle_deg', 'Rotation error (°)', .197, '°')):
        curves = np.array([[c['methods'][k][metric]['curve'] for k, *_ in METHODS]
                           for c in cameras], float)
        if curves.shape != (2, 3, 60) or not np.isfinite(curves).all() or curves.min() < 0:
            raise ValueError('Expected six seconds of matched 10 Hz errors')
        _label(fig, left, bottom-.07, 'Mean', 11.6, SOFT)
        for col, (x, values) in enumerate(zip(centers, curves)):
            ax = _axes(fig, [x-.102, bottom, .204, .204])
            for j, (curve, (name, _, color, style)) in enumerate(zip(values, METHODS)):
                ax.plot(time, curve, lw=2.25 if name != 'reset' else 1.95,
                        ls=style, color=color, solid_capstyle='round')
                avg = cameras[col]['methods'][name][metric]['mean']
                _label(fig, x+(j-1)*.073, bottom-.07, f'{avg:.1f}{unit}', 11.4, color, True, 'center')
            ax.set_ylim(0, max(.1, curves.max()*1.08))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.set_xlim(0, 6)
            ax.set_xticks([0, 2, 4, 6], ['0', '2 s', '4 s', '6 s'])
            if col == 0:
                ax.set_ylabel(ylabel, color=INK, fontsize=12, labelpad=6)
            else:
                ax.tick_params(labelleft=False)


def plot(root):
    root = Path(root)
    def read(name):
        return json.loads((root/'scores'/f'{name}.json').read_text(encoding='utf8'))

    fig = plt.figure(figsize=(16, 10.6), facecolor=PAPER)
    try:
        _label(fig, .036, .947, 'Vision feedback for pushing and tumbling', 25, bold=True)
        _label(fig, .964, .947, 'V15    /    ISAAC SIM    /    RIGID MOTION', 11.7, RUST, True, 'right')
        _line(fig, .036, .899, .964)
        _robot(fig, plt.imread(root/'launch.jpg'), read('robot'))
        _tumbling(fig, [read(k)['camera'] for k in ('test', 'tilt')])
        _line(fig, .036, .07, .964)
        _label(fig, .036, .033, 'Bars show final XY distance by layout. Positive gain favors replanning.', 10.5, SOFT)
        _label(fig, .471, .033, 'Each split uses eight matched trials. Both 1 Hz updates take effect after scoring.', 10.5, SOFT)
        fig.savefig(root/'results.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
