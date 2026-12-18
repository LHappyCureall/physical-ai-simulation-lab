"""Compare recursive reranking and V22 forecasts on the same executed pushes."""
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


MODES = [('v22', 'V22', RUST), ('single', 'Single', '#24699b'),
         ('multi', 'Multi', PURPLE), ('residual', 'Residual', GREEN)]


def _panel(fig, left, right, labels, title):
    _label(fig, left, .477, title, 13.4, bold=True)
    ax = _axes(fig, [left, .297, right-left, .146])
    ax.set_xlim(-.5, len(labels)-.5)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    return ax


def _panels(fig, scores):
    cases = scores['cases']
    _label(fig, LEFT, .555, 'Final distance to goal', 17.4, bold=True)
    labels = [f"{r['split'][0].upper()}{r['source_case']:02d}" for r in cases]
    ax = _panel(fig, .061, .477, labels, 'XY distance (mm)')
    ax.axvline(5.5, color=SOFT, lw=1, ls='--')
    for j, (mode, name, color) in enumerate(MODES):
        _swatch(fig, LEFT+.11*j, .516, name, color)
        final = np.asarray([case[mode]['final_mm'] for case in cases])
        if (not np.isfinite(final).all() or final.min() < 0
                or not np.isclose(final.mean(), scores[mode]['mean_final_mm'])
                or (final <= 10).sum() != scores[mode]['within_10_mm']):
            raise ValueError(f'Inconsistent goal summary for {mode}')
        ax.bar(np.arange(len(labels))+(j-1.5)*.2, final, .18, color=color)
    mu = [case['target_friction'] for case in cases[::6]]
    _label(fig, .061, .245, f'L   Low friction   μ = {mu[0]:.3f}', 11.5, SOFT)
    _label(fig, .477, .245, f'H   High friction   μ = {mu[1]:.3f}', 11.5, SOFT, align='right')
    _label(fig, .530, .555, 'Forecast errors after the probe', 17.4, bold=True)
    _swatch(fig, .530, .516, 'V22 proposal model', RUST)
    _swatch(fig, .754, .516, 'Recursive rollout', GREEN)
    for left, right, title, suffix in [(.543, .719, 'Rotation (°)', 'angle_deg'),
                                       (.780, RIGHT, '3D position (mm)', 'xyz_mm')]:
        variants = MODES[1:]
        ax = _panel(fig, left, right, [name for _, name, _ in variants], title)
        for j, (field, color) in enumerate([('predicted', RUST), ('rollout', GREEN)]):
            values = np.array([scores[m]['on_selected'][f'{field}_target_{suffix}']
                               for m, _, _ in variants], float)
            valid = np.isfinite(values)
            if not np.array_equal(valid, [scores[m]['reranked'] > 0 for m, _, _ in variants]):
                raise ValueError('Invalid count of paired endpoint errors')
            ax.bar(np.arange(3)[valid]+(j-.5)*.36, values[valid], .332, color=color)
    _label(fig, .530, .245, 'Each pair compares two forecasts for the same executed pushes.', 11.5, SOFT)


def _summary(fig, scores):
    _label(fig, LEFT, .199, 'Policy', 12.3, SOFT)
    columns = [(.241, 'Mean distance'), (.332, '≤ 10 mm'), (.429, 'Contacts'),
               (.566, 'Changed choices'), (.670, 'Guard locks'), (.817, 'Closer than V22'),
               (RIGHT, 'Losses > 5 mm')]
    for x, label in columns:
        _label(fig, x, .199, label, 12.1, SOFT, align='right')
    _line(fig, LEFT, .179, RIGHT)
    for i, (mode, name, color) in enumerate(MODES):
        y = .156-i*.033
        _swatch(fig, LEFT, y, name, color)
        m = scores[mode]
        fields = [_value(m['mean_final_mm'], ' mm'), f"{m['within_10_mm']} / 12",
                  f"{m['pair_contact']['strokes']} / {m['strokes']}"]
        if mode == 'v22':
            fields.extend(['—']*4)
        else:
            pair = scores['paired']['v22_vs_'+mode]
            fields.extend([f"{m['rerank_changes']} / {m['reranked']}", str(m['guard_locked']),
                           f"{pair['wins']} / 12", str(pair['losses_over_5mm'])])
        for (x, _), text in zip(columns, fields):
            _label(fig, x, y, text, 12.5, INK, align='right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    rows = scores['cases']
    if (scores['layouts'] != 12 or [(r['split'], r['source_case']) for r in rows]
            != [(s, i) for s in ('low', 'high') for i in range(6)]):
        raise ValueError('Expected all twelve V24 layouts in cohort order')
    fig = plt.figure(figsize=(18, 13.1), facecolor=PAPER)
    try:
        _label(fig, LEFT, .951, 'Franka tests candidate pushes with recursive rollouts', 24, bold=True)
        _label(fig, RIGHT, .951, 'V24    /    ISAAC SIM    /    48 TRIALS', 12.2, RUST, True, 'right')
        _line(fig, LEFT, .907, RIGHT)
        _sequence(fig, root, rows[0], mode='residual', label='Residual', pose_key='rollout_target_pose',
                  caption='The outline shows the rollout after the first probe. The cross marks the goal.')
        _line(fig, LEFT, .593, RIGHT)
        _panels(fig, scores)
        _line(fig, LEFT, .222, RIGHT)
        _summary(fig, scores)
        _line(fig, LEFT, .038, RIGHT)
        _label(fig, LEFT, .019, 'Contacts count pushes where the yellow piece touched a neighbor.', 11.5, SOFT)
        _label(fig, RIGHT, .019, 'A changed choice replaces the leading V22 proposal for that observation.',
               11.5, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
