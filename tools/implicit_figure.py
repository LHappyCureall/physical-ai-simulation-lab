"""Render V26 paired goal errors, measured neighbor motion and scenario constraints."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.spatial_figure import LEFT, RIGHT, _sequence, _swatch, _value
from tools.pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


POLICIES = [('v22', 'V22', RUST), ('v24', 'V24', '#24699b'),
            ('expected', 'Expected', PURPLE), ('risk', 'Risk', GREEN)]


def _charts(fig, scores):
    rows = scores['cases']
    limit = scores['limit_mm']
    labels = [f"{r['split'][0].upper()}{r['source_case']:02d}" for r in rows]
    _label(fig, LEFT, .557, 'Four policies on 12 matched layouts', 17.8, bold=True)
    for i, (_, name, color) in enumerate(POLICIES):
        _swatch(fig, .54+.114*i, .557, name, color)
    for start, key, title, threshold in [
            (.061, 'final_mm', 'Final target distance (mm)', 10.),
            (.548, 'max_endpoint_mm', 'Maximum neighbor drift at push endpoints (mm)', limit)]:
        _label(fig, start, .501, title, 14.2, bold=True)
        ax = _axes(fig, [start, .296, .416, .165])
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.set_xlim(-.5, len(labels)-.5)
        ax.tick_params(labelsize=11.4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.axvline(5.5, color=SOFT, lw=1, ls=':')
        for i, (mode, _, color) in enumerate(POLICIES):
            values = np.array([r[mode][key] for r in rows])
            m = scores[mode]
            if (not np.isfinite(values).all() or values.min() < 0.
                    or not np.isclose(m['mean_'+key], values.mean())
                    or (key == 'final_mm' and (values <= 10).sum() != m['within_10_mm'])
                    or (key != 'final_mm' and (values > limit).sum() != m['endpoint_violations'])):
                raise ValueError(f'Inconsistent {mode} summary for {key}')
            ax.bar(np.arange(len(values))+(i-1.5)*.202, values, .175, color=color)
        ax.axhline(threshold, color=INK, lw=1.3, ls=(0, (4, 4)), zorder=4)
        ax.set_ylim(0., max(1.15*threshold, ax.get_ylim()[1]*1.05))
    mu = [r['target_friction'] for r in rows[::6]]
    _label(fig, .061, .243, f'L   Low friction  μ = {mu[0]:.3f}       H   High friction  μ = {mu[1]:.3f}',
           11.6, SOFT)
    _label(fig, .548, .243, f'Dashed lines mark the 10 mm goal tolerance and {limit:g} mm drift limit.',
           11.6, SOFT)


def _summary(fig, scores):
    _label(fig, LEFT, .194, 'Policy', 12.1, SOFT)
    columns = [(.25, 'Mean goal error'), (.36, 'Mean max drift'), (.49, 'Over limit'),
               (.618, 'Both met'), (.745, 'Mean CVaR'), (.86, 'Fallbacks'), (RIGHT, 'Switches')]
    for x, name in columns:
        _label(fig, x, .194, name, 12.1, SOFT, align='right')
    _line(fig, LEFT, .174, RIGHT)
    for i, (mode, name, color) in enumerate(POLICIES):
        y = .153-.030*i
        _swatch(fig, LEFT, y, name, color)
        m = scores[mode]
        stats = m['mpc']
        fields = [_value(m['mean_final_mm'], ' mm'), _value(m['mean_max_endpoint_mm'], ' mm'),
                  f"{m['endpoint_violations']} / 12", f"{m['within_10_mm_and_limit']} / 12",
                  _value(stats['cvar_mm'], ' mm')]
        if mode == 'risk':
            fields.extend([str(stats['fallback']),
                           f"{stats['push_changed_vs_expected']} / {stats['decisions']}"])
        else:
            fields.extend(['—', '—'])
        for (x, _), text in zip(columns, fields):
            _label(fig, x, y, text, 12.5, INK, align='right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    rows = scores['cases']
    if (scores['layouts'] != 12 or [(r['split'], r['source_case']) for r in rows]
            != [(s, i) for s in ('low', 'high') for i in range(6)]):
        raise ValueError('Expected twelve V26 layouts in cohort order')
    fig = plt.figure(figsize=(18, 13.1), facecolor=PAPER)
    try:
        _label(fig, LEFT, .951, 'Franka weighs goal accuracy against neighbor motion', 24.1, bold=True)
        _label(fig, RIGHT, .951, 'V26    /    ISAAC SIM    /    48 TRIALS', 12.2, RUST, True, 'right')
        _line(fig, LEFT, .907, RIGHT)
        _sequence(fig, root, rows[0], mode='risk', label='Risk',
                  caption='The outline shows the nominal forecast. The cross marks the goal.')
        _line(fig, LEFT, .593, RIGHT)
        _charts(fig, scores)
        _line(fig, LEFT, .219, RIGHT)
        _summary(fig, scores)
        _line(fig, LEFT, .043, RIGHT)
        tail = 1.-scores['alpha']
        _label(fig, LEFT, .021, f'CVaR averages the worst {tail:.0%} of forecast drift by posterior probability.',
               11.3, SOFT)
        _label(fig, RIGHT, .021, 'Switches count pushes changed by the limit for the same observation.',
               11.3, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
