"""Render the V27 and V28 solver, rollout and camera comparisons from JSON."""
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


BLUE = '#285e94'
PALE = '#e3ebe3'
SOLVERS = (('scalar', 'Scalar', '#916018'), ('block', 'Block', PURPLE),
           ('adaptive', 'Adaptive', BLUE), ('tight', 'Tight', SOFT))
MODELS = (
    ('v25', 'V25', RUST, 's', (0, (4, 2))),
    ('analytic', 'Analytic', PURPLE, '^', (0, (1, 1))),
    ('adaptive', 'V27', BLUE, 'D', (0, (6, 2, 1, 2))),
    ('mean', 'Mean of 3', GREEN, 'o', '-'),
)
TIMES = np.arange(6, 85, 6)


def _bar(fig, x, y, width, proportion, color):
    if not 0 <= proportion <= 1:
        raise ValueError('Invalid bar length')
    for level, fill in ((1., PALE), (proportion, color)):
        fig.add_artist(Rectangle((x, y-.009), width*level, .018, fc=fill,
                                 transform=fig.transFigure, ec='none'))


def _residual(fig, local):
    _label(fig, .034, .841, 'Residuals above tolerance', 17, INK, True)
    _label(fig, .034, .799, 'Share of steps with a final relative residual above 0.1%', 12, SOFT)
    for x, heading in ((.034, 'V27 solver'), (.144, 'Impact step'), (.269, 'Full window')):
        _label(fig, x, .741, heading, 11.8, INK, True)
    _label(fig, .443, .741, 'CG / step', 11.8, INK, True, 'right')
    for y, (mode, name, color) in zip((.685, .632, .579, .526), SOLVERS):
        _label(fig, .034, y, name, 12.6, color, True)
        hit = local['impact_step_solver'][mode]
        all_steps = local['methods'][mode]['solver']
        if hit['solves'] != local['windows'] or all_steps['solves'] != 12*local['windows']:
            raise ValueError('Unexpected counts in the two contact experiments')
        for x, sample in ((.144, hit), (.269, all_steps)):
            share = sample['loose']/sample['solves']
            _bar(fig, x, y, .049, share, color)
            _label(fig, x+.105, y, f'{share:.1%}', 12.1, color, True, 'right')
        _label(fig, .443, y, f"{all_steps['inner']/all_steps['solves']:.1f}", 12, INK, True, 'right')
    _line(fig, .034, .487, .443)
    _label(fig, .034, .454, 'Matched impact starts  ·  mean CG iterations per step over 200 ms', 10.9, SOFT)


def _open(fig, five, eight):
    _label(fig, .494, .841, 'Open-loop rotation error', 17, INK, True)
    _label(fig, .494, .799, 'Six-second means across 16 eight-body worlds', 12, SOFT)
    ax = _axes(fig, [.536, .575, .421, .19])
    ax.set_xlim(3, 87)
    ax.set_xticks(TIMES, [f'{s} s' for s in TIMES])
    ax.tick_params(axis='x', labelsize=9.8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter('{x:g}°')
    ax.margins(y=.13)
    _label(fig, .494, .524, 'Run mean', 11, SOFT, True)
    for y, name in ((.484, '24 s · 5 bodies'), (.448, '84 s · 8 bodies')):
        _label(fig, .494, y, name, 11.4, INK, True)
    for j, (key, label, color, marker, dash) in enumerate(MODELS):
        x = .633+j*.095
        values = np.asarray(eight['methods'][key]['six_second_deg'])
        if values.shape != TIMES.shape or not np.isfinite(values).all():
            raise ValueError(f'Expected fourteen complete intervals for {key}')
        np.testing.assert_allclose(values.mean(), eight['methods'][key]['angle_deg']['mean'], atol=1.e-5)
        fill = color if key == 'mean' else PAPER
        ax.plot(TIMES, values, color=color, marker=marker, ls=dash, lw=2.1, ms=5.5,
                mfc=fill, mew=1.6)
        fig.add_artist(Line2D([x-(.016, .025, .016, .03)[j]], [.524], marker=marker,
                              color=color, ms=6, mew=1.6, mfc=fill, transform=fig.transFigure))
        _label(fig, x+.007, .524, label, 11.5, color, True, 'center')
        for y, record in ((.484, five), (.448, eight)):
            angle = record['methods'][key]['angle_deg']['mean']
            _label(fig, x, y, f'{angle:.2f}°', 12.3, color, True, 'center')


def _pose(fig, local):
    _label(fig, .034, .366, 'Pose error at 200 ms', 16.5, INK, True)
    _label(fig, .034, .325, f"{local['windows']} impact windows across {local['worlds']} five-body worlds", 12, SOFT)
    series = [('v25', 'V25', RUST), *SOLVERS[:3]]
    rows = [local['methods'][k]['step_12'] for k, _, _ in series]
    values = np.array([[row[m] for m in ('xyz_mm', 'angle_deg')] for row in rows])
    _label(fig, .034, .274, 'Solver', 11.8, INK, True)
    for x, title in ((.144, 'Position · mm'), (.306, 'Rotation · °')):
        _label(fig, x, .274, title, 11.8, INK, True)
    for pos, (_, name, color), row in zip((.226, .182, .138, .094), series, values):
        _label(fig, .034, pos, name, 12.4, color, True)
        for x, value, peak in zip((.144, .306), row, values.max(0)):
            _bar(fig, x, pos, .085, value/peak, color)
            _label(fig, x+.137, pos, f'{value:.2f}', 12.3, color, True, 'right')


def _camera(fig, vision):
    _label(fig, .494, .366, 'RGB-D restarts and spin correction', 16.5, INK, True)
    _label(fig, .494, .325, f"{vision['worlds']} five-body worlds  ·  {vision['seconds']:g} s  ·  impact window of 1 s", 12, SOFT)
    _label(fig, .494, .26, 'Method', 11.8, INK, True)
    _label(fig, .716, .272, 'Run mean', 11.8, INK, True, 'center')
    _label(fig, .892, .272, 'After impact 2', 11.8, INK, True, 'center')
    cols = (.676, .756, .852, .932)
    for x, label in zip(cols, ('1 Hz · °', '5 Hz · °', '5 Hz · °', '5 Hz · mm')):
        _label(fig, x, .236, label, 11.3, SOFT, True, 'center')
    for y, (key, label, color) in zip((.188, .141, .094),
            (('v25_raw', 'V25 restart', RUST), ('raw', 'V27 restart', BLUE), ('feedback', 'V28 spin', GREEN))):
        slow, fast = (vision['methods'][f'{key}_{hz}hz'] for hz in (1, 5))
        _label(fig, .494, y, label, 12.3, color, True)
        row = [slow['angle_deg']['mean'], fast['angle_deg']['mean'],
               fast['angle_deg']['repeat'], fast['xyz_mm']['repeat']]
        for x, value in zip(cols, row):
            _label(fig, x, y, f'{value:.2f}', 12.7, color, True, 'center')


def draw(root):
    root = Path(root)

    def read(key):
        return json.loads((root/f'scores/{key}.json').read_text(encoding='utf8'))

    five, eight, local, vision = map(read, ('i27five', 'i27eight', 'local', 'vision'))
    if (local['source_sha256'] != vision['source_sha256'] or local['model_sha256'] != vision['model_sha256']
            or local['windows'] != local['first']+local['second']
            or vision['repeat_worlds'] != vision['worlds']):
        raise ValueError('Mismatched local and RGB-D experiments')
    fig = plt.figure(figsize=(17, 10.2), facecolor=PAPER)
    _label(fig, .034, .942, 'Rigid-body contact solves and rotation drift', 23, INK, True)
    _label(fig, .966, .942, 'V27   /   V28', 13, RUST, True, 'right')
    _line(fig, .034, .895, .966)
    fig.add_artist(Line2D([.469, .469], [.088, .861], transform=fig.transFigure, color=RULE, lw=1))
    _line(fig, .034, .41, .443)
    _line(fig, .494, .41, .966)
    _residual(fig, local)
    _open(fig, five, eight)
    _pose(fig, local)
    _camera(fig, vision)
    _line(fig, .034, .059, .966)
    _label(fig, .034, .029, 'V25 uses 60 Hz steps in local and open-loop trials, adaptive steps for RGB-D.', 10.7, SOFT)
    _label(fig, .966, .029, 'The three-model mean combines V27, its training control and the analytic solver.', 10.7, SOFT, align='right')
    fig.savefig(root/'summary.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    draw(cli.parse_args().root)
