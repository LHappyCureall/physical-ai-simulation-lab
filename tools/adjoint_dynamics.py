"""Compare open-loop pose error and RGB-D restarts from the V29 score files."""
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
from tools.pose_figure import GREEN, INK, PAPER, PURPLE, RULE, RUST, SOFT, _axes, _label, _line


BLUE = '#2b6595'
PALE = '#e2eae3'
OPEN = (
    ('v27', 'V27', RUST, 's', (0, (4, 2))),
    ('control', 'Control', PURPLE, '^', (0, (1, 1))),
    ('full', 'V29 full', BLUE, 'D', (0, (6, 2, 1, 2))),
    ('equal', 'Equal mix', GREEN, 'o', '-'),
)
CAMERA = (
    ('v27_raw', 'V27 restart', RUST),
    ('v28_feedback', 'V27 + V28 spin', RUST),
    ('raw', 'V29 restart', BLUE),
    ('spin', 'V29 + V28 spin', BLUE),
    ('feedback', 'V29 gated', GREEN),
)
MEASURES = (('xyz_mm', 'six_second_mm', 'Position error', 'mm'),
            ('angle_deg', 'six_second_deg', 'Rotation error', '°'))


def _blocks(record, method, metric, series):
    data, capture = record['methods'][method], record['capture']
    seconds = capture['ticks']/capture['physics_hz']
    values = np.asarray(data[series])
    if (values.shape != (seconds//6,) or seconds % 6 or not np.isfinite(values).all()
            or np.any(values < 0)):
        raise ValueError(f'Incomplete six-second means for {method}')
    np.testing.assert_allclose(values.mean(), data[metric]['mean'], atol=1.e-5)
    return values


def _panel(fig, x, measure, short, long):
    metric, series, title, unit = measure
    _label(fig, x, .776, title+' · '+unit, 16, INK, True)
    ax = _axes(fig, [x+.040, .505, .398, .223])
    times = np.arange(6, 85, 6)
    ax.set_xlim(3, 87)
    ax.set_xticks(times, [str(t) for t in times])
    ax.tick_params(axis='x', labelsize=10.8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter('{x:g}')
    ax.margins(y=.16)
    _label(fig, x+.444, .776, 'Interval end · s', 11.3, SOFT, align='right')
    _label(fig, x, .426, 'Run mean', 11, SOFT, True)
    for y, label in ((.385, '24 s · 5 bodies'), (.343, '84 s · 8 bodies')):
        _label(fig, x, y, label, 11.2, INK, True)
    for j, (key, name, color, marker, dash) in enumerate(OPEN):
        trend = _blocks(long, key, metric, series)
        fill = color if key == 'equal' else PAPER
        ax.plot(times, trend, color=color, marker=marker, ls=dash, lw=2.2, ms=6,
                mew=1.45, mfc=fill)
        col = x+.138+j*.089
        offset = (.014, .024, .026, .030)[j]
        fig.add_artist(Line2D([col-offset], [.426], transform=fig.transFigure,
                              color=color, marker=marker, ms=5.8, mew=1.45, mfc=fill))
        _label(fig, col+.007, .426, name, 10.8, color, True, 'center')
        for y, value in ((.385, _blocks(short, key, metric, series).mean()), (.343, trend.mean())):
            _label(fig, col, y, f'{value:.2f}', 12.2, color, True, 'center')


def _camera(fig, vision):
    _line(fig, .034, .304, .966)
    _label(fig, .034, .257, '5 Hz RGB-D feedback after the second impact', 16.5, INK, True)
    _label(fig, .966, .257, f"Next 1 s  ·  {vision['repeat_worlds']} five-body worlds", 12, SOFT, align='right')
    rows = [vision['methods'][name+'_5hz'] for name, *_ in CAMERA]
    values = np.array([[row[metric]['repeat'] for metric, *_ in MEASURES] for row in rows])
    if not np.isfinite(values).all() or np.min(values) <= 0:
        raise ValueError('Expected positive post-impact errors')
    _label(fig, .034, .149, 'Position · mm', 11.9, INK, True)
    _label(fig, .034, .101, 'Rotation · °', 11.9, INK, True)
    for i, ((_, name, color), row) in enumerate(zip(CAMERA, values)):
        x = .172+i*.164
        _label(fig, x, .201, name, 11.8, INK, True)
        for y, v, peak in zip((.149, .101), row, values.max(0)):
            for fraction, fill in ((1., PALE), (v/peak, color)):
                fig.add_artist(Rectangle((x, y-.009), .083*fraction, .018,
                                         transform=fig.transFigure, fc=fill, ec='none'))
            _label(fig, x+.131, y, f'{v:.2f}', 12.5, color, True, 'right')


def draw(root):
    root = Path(root)

    def read(key):
        return json.loads((root/f'scores/{key}.json').read_text(encoding='utf8'))

    short, long, vision = map(read, ('a29five', 'a29eight', 'vision'))
    for record, objects, seconds in ((short, 5, 24), (long, 8, 84)):
        capture = record['capture']
        if capture['objects'] != objects or capture['ticks'] != capture['physics_hz']*seconds:
            raise ValueError('Unexpected rollout benchmark')
    if (vision['source_sha256'] != short['capture']['sha256'] or vision['seconds'] != 24
            or vision['objects'] != 5 or vision['worlds'] != 8):
        raise ValueError('Mismatched camera and five-body recordings')
    fig = plt.figure(figsize=(16.8, 10), facecolor=PAPER)
    _label(fig, .034, .942, 'Rigid-body forecasts and camera feedback', 23, INK, True)
    _label(fig, .966, .942, 'V29   /   ISAAC SIM', 12.5, RUST, True, 'right')
    _line(fig, .034, .897, .966)
    _label(fig, .034, .845, 'Open-loop drift over 84 seconds', 17.3, INK, True)
    _label(fig, .966, .845, f"Six-second means  ·  {long['capture']['worlds']} eight-body worlds  ·  "
           f"24 s comparison across {short['capture']['worlds']} five-body worlds",
           12, SOFT, align='right')
    fig.add_artist(Line2D([.500, .500], [.329, .795], transform=fig.transFigure, color=RULE, lw=1))
    for x, measure in zip((.034, .522), MEASURES):
        _panel(fig, x, measure, short, long)
    _camera(fig, vision)
    _line(fig, .034, .061, .966)
    _label(fig, .034, .030, 'The training control omits the momentum and energy losses.', 10.7, SOFT)
    _label(fig, .966, .030, 'Equal mix averages V27 and V29 poses, then corrects floor and pair overlap.',
           10.7, SOFT, align='right')
    fig.savefig(root/'dynamics.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    draw(cli.parse_args().root)
