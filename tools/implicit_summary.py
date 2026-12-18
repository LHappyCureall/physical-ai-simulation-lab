"""Render the V25 and V26 overview from the published JSON score files."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pose_figure import GREEN, INK, PAPER, PURPLE, RULE, RUST, SOFT, _axes, _label, _line


BLUE = '#285e94'
PALE = '#e3ebe3'
BEYOND = '#f5e7d4'
MEASURES = ('xyz_mm', 'angle_deg')
MODELS = (
    ('v21', 'V21', RUST, 's', (0, (4, 2))),
    ('v24', 'V24 hybrid', PURPLE, '^', (0, (1, 1))),
    ('adaptive', 'V25 adaptive', BLUE, 'D', (0, (6, 2, 1, 2))),
    ('ensemble', 'Ensemble', GREEN, 'o', '-'),
)
TIMES = np.arange(6, 73, 6)


def _bars(fig, levels, series, values):
    values = np.asarray(values)
    if not np.isfinite(values).all() or np.min(values) <= 0:
        raise ValueError('Expected finite positive error measurements')
    y = levels[0]+.055
    for x, label in zip((.195, .322), ('Position · mm', 'Rotation · °')):
        _label(fig, x, y, label, 11.6, INK, True)
    for pos, (name, color), row in zip(levels, series, values):
        _label(fig, .035, pos, name, 12.3, INK, True)
        for x, value, peak in zip((.195, .322), row, values.max(0)):
            for length, fill in ((1., PALE), (value/peak, color)):
                fig.add_artist(Rectangle((x, pos-.009), .061*length, .018, fc=fill,
                                         transform=fig.transFigure, ec='none'))
            _label(fig, x+.109, pos, f'{value:.2f}', 12.2, color, True, 'right')


def _impact(fig, local):
    _label(fig, .035, .837, 'Impact forecasts at 200 ms', 17, INK, True)
    _label(fig, .035, .793, f"{local['windows']} measured starts  ·  {local['worlds']} five-body worlds", 12, SOFT)
    rows = [local['methods'][k]['step_12'] for k in ('explicit', 'fixed', 'adaptive')]
    series = [('Explicit', RUST), ('Fixed step', PURPLE), ('Adaptive step', BLUE)]
    _bars(fig, [.683, .623, .563], series, [[row[m] for m in MEASURES] for row in rows])
    _line(fig, .035, .523, .431)
    _label(fig, .035, .486, 'Reduction vs. explicit', 11.7, INK, True)
    for x, m in zip((.304, .431), MEASURES):
        change = 1-rows[-1][m]/rows[0][m]
        _label(fig, x, .486, f'{change:.1%}', 14, BLUE, True, 'right')


def _camera(fig, vision):
    _label(fig, .035, .384, 'RGB-D after the second impact', 16.5, INK, True)
    _label(fig, .035, .341, f"Next 1 s  ·  {vision['repeat_worlds']} five-body worlds  ·  5 Hz updates", 12, SOFT)
    names = [('V24 feedback', PURPLE), ('V25 restarts', BLUE), ('Equal blend', SOFT), ('V26 weighted', GREEN)]
    rows = [vision['methods'][k+'_5hz'] for k in ('v24_feedback', 'raw', 'equal', 'feedback')]
    _bars(fig, [.241, .190, .139, .088], names, [[row[m]['repeat'] for m in MEASURES] for row in rows])


def _time_axis(fig, y, height):
    ax = _axes(fig, [.532, y, .422, height])
    ax.set_xlim(3, 75)
    ax.set_xticks(TIMES, [f'{t} s' for t in TIMES])
    ax.tick_params(axis='x', labelsize=10.4)
    return ax


def _open(fig, five, eight):
    _label(fig, .487, .837, 'Open-loop rotation error', 17, INK, True)
    _label(fig, .487, .793, '16 eight-body worlds  ·  six-second means and full-run averages', 11.8, SOFT)
    ax = _time_axis(fig, .585, .176)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter('{x:g}°')
    ax.margins(y=.13)
    _label(fig, .487, .532, 'Run mean', 10.8, SOFT, True)
    for y, name in ((.496, '18 s · 5 bodies'), (.462, '72 s · 8 bodies')):
        _label(fig, .487, y, name, 11.3, INK, True)
    for j, (key, label, color, marker, dash) in enumerate(MODELS):
        x = .624+j*.098
        values = np.asarray(eight['methods'][key]['six_second_deg'])
        if values.shape != TIMES.shape or not np.isfinite(values).all():
            raise ValueError(f'Expected twelve complete intervals for {key}')
        np.testing.assert_allclose(values.mean(), eight['methods'][key]['angle_deg']['mean'], atol=1.e-5)
        ax.plot(TIMES, values, color=color, marker=marker, ls=dash, lw=2.2, ms=6.0,
                mfc=color if key == 'ensemble' else PAPER, mew=1.5)
        fig.add_artist(Line2D([x-(.015, .031, .037, .03)[j]], [.532], marker=marker, color=color, ms=6.0, mew=1.5,
                              mfc=color if key == 'ensemble' else PAPER, transform=fig.transFigure))
        _label(fig, x+.007, .532, label, 10.8, color, True, 'center')
        for y, record in ((.496, five), (.462, eight)):
            mean = record['methods'][key]['angle_deg']['mean']
            _label(fig, x, y, f'{mean:.2f}°', 12.1, color, True, 'center')


def _coverage(fig, report):
    info = report['i25eight']['angle_deg']['ensemble']
    blocks = info['blocks']
    np.testing.assert_array_equal([b['end_s'] for b in blocks], TIMES)
    data = np.array([b['coverage'] for b in blocks])
    if not np.all((data >= 0) & (data <= 1)):
        raise ValueError('Invalid coverage fractions')
    _label(fig, .487, .384, 'Ensemble rotation bound', 16.5, INK, True)
    _label(fig, .487, .341, 'Target coverage 90% (dashed)  ·  shading marks extrapolation after 60 s', 11.4, SOFT)
    ax = _time_axis(fig, .133, .17)
    ax.axvspan(63, 75, color=BEYOND, zorder=-1)
    ax.axhline(.9, color=RUST, ls=(0, (5, 3)), lw=1.7)
    ax.plot(TIMES, data, color=GREEN, marker='o', ms=6.0, lw=2.2)
    ax.set_ylim(max(0, min(.8, np.floor(data.min()*10-1)/10)), 1.02)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _label(fig, .487, .074, f"Overall coverage   {info['coverage']:.1%}", 12.1, GREEN, True)
    _label(fig, .965, .074, f"Mean upper bound   {info['mean_upper']:.1f}°", 12.1, INK, True, 'right')


def draw(root):
    def read(key):
        return json.loads((root/f'scores/{key}.json').read_text(encoding='utf8'))

    five, eight, report, local, vision = map(read, ('i25five', 'i25eight', 'uncertainty', 'local', 'vision'))
    if (local['source_sha256'] != vision['source_sha256'] or local['model_sha256'] != vision['model_sha256']
            or local['windows'] != local['first']+local['second']):
        raise ValueError('Mismatched local and RGB-D scores')
    fig = plt.figure(figsize=(16.2, 10), facecolor=PAPER)
    _label(fig, .035, .943, 'Rigid-body forecasts from 200 ms to 72 seconds', 23, INK, True)
    _label(fig, .965, .943, 'V25   /   V26', 13, RUST, True, 'right')
    _line(fig, .035, .893, .965)
    fig.add_artist(Line2D([.459, .459], [.074, .855], transform=fig.transFigure, color=RULE, lw=1))
    _line(fig, .035, .432, .431)
    _line(fig, .487, .432, .965)
    _impact(fig, local)
    _camera(fig, vision)
    _open(fig, five, eight)
    _coverage(fig, report)
    fig.savefig(root/'summary.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    draw(cli.parse_args().root)
