"""Render the paired V16 Franka trials and 10 Hz markerless pose benchmarks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

if __package__:
    from .pose_figure import GREEN, INK, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line
else:
    from pose_figure import GREEN, INK, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line


POLICIES = (
    ('open', 'Plan once', RUST),
    ('closed', 'Replan', PURPLE),
    ('guarded', 'Guarded', GREEN),
)
METHODS = (
    ('open', 'Open loop', RUST, '-'),
    ('slow', 'RGB-D 1 Hz', PURPLE, (0, (3, 1.8))),
    ('optical', 'RGB-D 5 Hz', GREEN, '-'),
)
HORIZONS = (12, 24)
LEFT, RIGHT = .035, .965
STEPS = (1, 2, 2.5, 5, 10)


def _summary(values, mean):
    """Require one complete, internally consistent error series."""
    if (not np.isfinite(values).all() or np.min(values) < 0
            or not np.isclose(np.mean(values), mean, atol=1e-5)):
        raise ValueError('Invalid errors or inconsistent mean')
    return float(mean)


def _robot(fig, photo, scores):
    cases = scores['cases']
    if len(cases) != 12 or [case['case'] for case in cases] != list(range(12)):
        raise ValueError('Expected 12 matched robot layouts in order')
    if photo.shape[:2] != (540, 960):
        raise ValueError('Expected the 960 x 540 studio image')
    end = .425
    _label(fig, LEFT, .854, 'Franka pushes', 18, bold=True)
    _label(fig, end, .854, '12 layouts', 14, SOFT, align='right')
    image = fig.add_axes([LEFT, .492, end-LEFT, .325])
    image.imshow(photo)
    image.axis('off')

    ax = _axes(fig, [.092, .147, end-.092, .205])
    idx = np.arange(len(cases))
    for j, (mode, name, color) in enumerate(POLICIES):
        values = np.array([case[mode]['final_mm'] for case in cases], float)
        mean = _summary(values, scores[mode]['mean_final_mm'])
        ax.bar(idx+(j-1)*.263, values, width=.24, color=color)
        x = LEFT+j*.135
        fig.add_artist(Rectangle((x, .452), .010, .015, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none'))
        _label(fig, x+.016, .459, name, 13.2, color, bold=True)
        _label(fig, x+.016, .414, f'{mean:.2f} mm', 14.5, color, bold=True)
    ax.set_xlim(-.57, len(idx)-.43)
    ax.set_xticks(idx, [f'{i:02d}' for i in idx])
    ax.set_ylim(0, max(.1, ax.get_ylim()[1]*1.03))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=STEPS))
    ax.tick_params(labelsize=12)
    ax.set_ylabel('Final XY miss (mm)', color=INK, fontsize=13, labelpad=6)
    _label(fig, .258, .086, 'Layout', 12, SOFT, align='center')


def _forecasts(fig, cameras):
    if any(c['worlds'] != 8 for c in cameras):
        raise ValueError('Expected eight camera worlds per set')
    left = .466
    _label(fig, left, .854, '3D pose forecasts', 18, bold=True)
    _label(fig, RIGHT, .854, '8 worlds per set   /   10 Hz', 13, SOFT, align='right')
    for x, (_, label, color, style) in zip((left, .628, .799), METHODS):
        _line(fig, x, .801, x+.026, color, 3, style)
        _label(fig, x+.034, .801, label, 13.3, color, bold=True)

    centers = (.615, .860)
    for x, seconds in zip(centers, HORIZONS):
        _label(fig, x, .750, f'{seconds} seconds', 14.3, bold=True, align='center')

    for metric, ylabel, bottom in (
            ('xyz_mm', 'Position error (mm)', .515),
            ('angle_deg', 'Rotation error (°)', .166)):
        # Match the y limits between horizons. Each curve already averages
        # all three bodies in each of eight synchronized camera worlds.
        peak = .1
        axes = []
        _label(fig, left, bottom-.072, 'Mean', 12, SOFT)
        for x, camera, seconds in zip(centers, cameras, HORIZONS):
            ax = _axes(fig, [x-.105, bottom, .210, .202])
            axes.append(ax)
            t = np.arange(1, 10*seconds+1)/10
            for j, (name, _, color, style) in enumerate(METHODS):
                series = camera['methods'][name][metric]
                values = np.asarray(series['curve'], float)
                if values.shape != t.shape:
                    raise ValueError(f'Expected {len(t)} samples for {name} {metric}')
                mean = _summary(values, series['mean'])
                peak = max(peak, values.max())
                ax.plot(t, values, lw=2.05, color=color, ls=style, solid_capstyle='round')
                _label(fig, x+(j-1)*.074, bottom-.072, f'{mean:.1f}', 13.3, color, True, 'center')
            ax.set_xlim(0, seconds)
            ticks = range(0, seconds+1, seconds//3)
            ax.set_xticks(list(ticks), [f'{s} s' if s else '0' for s in ticks])
            ax.tick_params(labelsize=12)
        for ax in axes:
            ax.set_ylim(0, peak*1.07)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=STEPS))
        axes[0].set_ylabel(ylabel, color=INK, fontsize=13, labelpad=6)
        axes[1].tick_params(labelleft=False)


def plot(root):
    root = Path(root)

    def read(name):
        return json.loads((root/'scores'/f'{name}.json').read_text(encoding='utf8'))

    fig = plt.figure(figsize=(16, 10.8), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, 'New shapes, one shared GRU', 27, bold=True)
        _label(fig, RIGHT, .949, 'V16    /    ISAAC SIM    /    MARKERLESS RGB-D', 12, RUST, True, 'right')
        _line(fig, LEFT, .901, RIGHT)
        _robot(fig, plt.imread(root/'launch.jpg'), read('robot'))
        _forecasts(fig, [read(k)['camera'] for k in ('test', 'long')])
        _line(fig, LEFT, .058, RIGHT)
        _label(fig, LEFT, .028, 'Mean final miss after up to three pushes per layout.', 12, SOFT)
        _label(fig, .466, .028, 'Curves average three bodies. RGB-D updates follow scoring.', 12, SOFT)
        fig.savefig(root/'results.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
