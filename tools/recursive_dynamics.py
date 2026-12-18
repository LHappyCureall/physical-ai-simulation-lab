"""Render the V23 and V24 evaluation overview from the published scores."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pose_figure import INK, GREEN, PAPER, PURPLE, RULE, RUST, SOFT, _axes, _label, _line

BLUE = '#30678e'
PALE = '#e5ebe3'
MEASURES = ('xyz_mm', 'angle_deg')
COLORS = (RUST, PURPLE, GREEN)


def _local(fig, local):
    """Start each window from one measured state. Bars share a zero per column."""
    rows = [local['methods'][key]['step_12'] for key in ('single', 'multi', 'residual')]
    values = np.array([[row[key] for key in MEASURES] for row in rows])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Expected positive local pose errors')
    _label(fig, .035, .826, 'Pose error at step 12', 16, bold=True)
    _label(fig, .035, .779, f"{local['windows']} impact windows  ·  {local['worlds']} five-body worlds", 11.5, SOFT)
    _label(fig, .035, .733, 'Each 200 ms forecast starts from a measured state.', 11.1, SOFT)
    labels = ('Single point', 'Multipoint', 'V23 residual')
    y = [.601, .530, .459]
    for i, (pos, name) in enumerate(zip(y, labels)):
        _label(fig, .035, pos, name, 11.7, INK, i == 2)
    for j, (x, label) in enumerate(((.156, 'Position · mm'), (.294, 'Rotation · °'))):
        _label(fig, x, .664, label, 11.3, INK, True)
        for i, (pos, value) in enumerate(zip(y, values[:, j])):
            for length, color in [(1., PALE), (value/values[:, j].max(), COLORS[i])]:
                fig.add_artist(Rectangle((x, pos-.009), .068*length, .018,
                                         transform=fig.transFigure, fc=color, ec='none'))
            _label(fig, x+.114, pos, f'{value:.2f}', 12.6, COLORS[i], True, 'right')
    _line(fig, .035, .414, .408)
    _label(fig, .035, .371, 'Reduction vs. single point', 11.7, INK, True)
    for x, ratio in zip((.270, .408), 1-values[-1]/values[0]):
        _label(fig, x, .371, f'{ratio:.1%}', 14.5, GREEN, True, 'right')


def _open_loop(fig, long):
    capture, rows = long['capture'], long['methods']
    seconds = capture['ticks']/capture['physics_hz']
    if seconds != 60 or capture['objects'] != 8:
        raise ValueError('Expected the full 60-second eight-body recording')
    times = np.arange(6., seconds+1, 6.)
    _label(fig, .449, .826, 'Open-loop rotation error', 16, bold=True)
    _label(fig, .449, .779, f"{capture['worlds']} eight-body worlds  ·  mean degrees per six-second interval", 11.5, SOFT)
    ax = _axes(fig, [.492, .422, .466, .268])
    handles = []
    for key, label, color, mark, style in (
        ('v21', 'V21', RUST, 's', (0, (4, 2))),
        ('multi', 'Multipoint', PURPLE, '^', (0, (1, 1))),
        ('reset', 'Training resets', BLUE, 'D', (0, (6, 2, 1, 2))),
        ('residual', 'V23 residual', GREEN, 'o', '-'),
    ):
        trend = np.asarray(rows[key]['six_second_deg'])
        if trend.shape != times.shape or not np.isfinite(trend).all():
            raise ValueError(f'Incomplete angle series for {key}')
        np.testing.assert_allclose(trend.mean(), rows[key]['angle_deg']['mean'], atol=1.e-5)
        line, = ax.plot(times, trend, color=color, linestyle=style, marker=mark,
                        lw=2.3, ms=6.3, label=label, mew=1.6,
                        mfc=color if key == 'residual' else PAPER)
        handles.append(line)
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.49, 1.01), borderaxespad=0,
              frameon=False, labelcolor=INK, handlelength=2.1, ncol=4,
              columnspacing=1.45, handletextpad=.55, fontsize=10.6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter('{x:g}°')
    ax.margins(x=.018, y=.13)
    ax.set_xticks(times, [f'{int(t)} s' for t in times])
    _label(fig, .449, .365, 'Mean over 60 s', 11.4, INK, True)
    _label(fig, .449, .325, 'After impact 2  ·  next 1 s', 11.4, INK, True)
    for x, name, key, color in ((.645, 'V21', 'v21', RUST), (.808, 'V23', 'residual', GREEN)):
        mean = rows[key]['angle_deg']['mean']
        impact = rows[key]['impacts']['2']['angle_deg']
        _label(fig, x, .365, f"{name}   {mean:.2f}°", 12.3, color, True)
        _label(fig, x, .325, f"{name}   {impact:.2f}°", 12.3, color, True)


def _camera(fig, vision):
    _line(fig, .035, .281, .965)
    _label(fig, .035, .229, 'After impact 2', 16, INK, True)
    _label(fig, .035, .173, f"{vision['repeat_worlds']} five-body worlds  ·  {vision['seconds']:g} s", 11.3, SOFT)
    _label(fig, .035, .122, 'Mean error over the next second', 11.2, SOFT)
    for x, name, key, color in (
        (.313, 'V23 open loop', 'open', RUST),
        (.482, 'V22 feedback', 'v22_feedback_5hz', PURPLE),
        (.650, 'V23 restarts', 'raw_5hz', BLUE),
        (.823, 'V24 feedback', 'feedback_5hz', GREEN),
    ):
        values = vision['methods'][key]
        _label(fig, x, .229, name, 12.6, INK, True)
        _label(fig, x, .170, f"{values['angle_deg']['repeat']:.2f}°", 19, color, True)
        _label(fig, x, .119, f"{values['xyz_mm']['repeat']:.2f} mm", 11.8, SOFT)
    _line(fig, .035, .082, .965)
    _label(fig, .035, .043, 'Impact 2 follows at least 100 ms without an object-pair impulse above 0.001 N·s.', 10.6, SOFT)
    _label(fig, .965, .043, 'All camera updates run at 5 Hz.', 10.6, SOFT, align='right')


def draw(root):
    def read(key):
        return json.loads((root/f'scores/{key}.json').read_text(encoding='utf8'))
    local, long, vision = map(read, ('local', 'r23eight', 'vision'))
    if (local['source_sha256'] != vision['source_sha256']
            or local['windows'] != local['first']+local['second']):
        raise ValueError('Mismatched local and visual experiments')
    fig = plt.figure(figsize=(15.5, 8.8), facecolor=PAPER)
    _label(fig, .035, .939, 'Rigid-body forecasts from 200 ms to 60 seconds', 22.5, INK, True)
    _label(fig, .965, .939, 'V23   /   V24', 13, RUST, True, 'right')
    _line(fig, .035, .886, .965)
    fig.add_artist(Line2D([.428, .428], [.318, .848], transform=fig.transFigure, color=RULE, lw=1))
    _local(fig, local)
    _open_loop(fig, long)
    _camera(fig, vision)
    fig.savefig(root/'dynamics.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    draw(cli.parse_args().root)
