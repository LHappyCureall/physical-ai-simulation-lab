"""Plot the four paired Franka policies and actual RGB frames from a single trial."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

if __package__:
    from .pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line
else:
    from pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line


LEFT, RIGHT = .035, .965
POLICIES = (
    ('blind', 'Blind', RUST),
    ('fixed', 'Fixed probe', '#24699b'),
    ('active', 'Active probe', PURPLE),
    ('risk', 'Risk-aware', GREEN),
)


def _sequence(fig, root, cases):
    # First trial using the full budget, irrespective of performance. Preserve early stops.
    case = max(cases, key=lambda row: row['risk']['strokes'])
    index = case['case']
    with np.load(root/'robot'/f'risk-{index:03d}.npz', allow_pickle=False) as z:
        frames = z['rgb']
        goal = z['goal']
        # Add a small cross at the projection of the goal on the table surface.
        p = z['K'] @ (z['T'][:3, :3].T @ (np.r_[goal, .10]-z['T'][:3, 3]))
        x, y = p[:2]/p[2]
        xy = z['state'][z['ticks'], 0, :2]
        errors = 1000*np.linalg.norm(xy-goal, axis=1)
    np.testing.assert_allclose(errors, case['risk']['distance_mm'], atol=1.e-4)
    if (frames.shape != (case['risk']['strokes']+1, 360, 640, 3) or len(frames) != len(errors)
            or len(frames) > 4 or not (8 <= x < 468 and 39 <= y < 321)):
        raise ValueError('Unexpected overhead image sequence or target position')
    mass = 1000*case['target_mass_kg']
    _label(fig, LEFT, .861, f'Risk-aware controller   /   Layout {index:02d}   /   {mass:.0f} g target', 14, bold=True)
    _label(fig, RIGHT, .861, 'Overhead RGB frames   ·   The cross marks the goal', 12, SOFT, align='right')
    gap = .012
    width = (RIGHT-LEFT-3*gap)/4
    height = width*fig.get_figwidth()/fig.get_figheight()*282/460
    start = LEFT+(4-len(frames))*(width+gap)/2
    for k, (frame, distance) in enumerate(zip(frames, errors)):
        left = start+k*(width+gap)
        ax = fig.add_axes([left, .615, width, height])
        ax.imshow(frame)
        ax.set(xlim=(7.5, 467.5), ylim=(320.5, 38.5))
        for color, size, weight in [(INK, 14, 4), ('white', 12, 2)]:
            ax.plot(x, y, marker='+', ms=size, mew=weight, mec=color)
        ax.axis('off')
        label = 'Start' if not k else f'After push {k}'
        _label(fig, left, .586, label, 12.8, bold=True)
        _label(fig, left+width, .586, f'{distance:.2f} mm', 13.3, GREEN, True, 'right')


def _comparison(fig, scores):
    cases = scores['cases']
    n = len(cases)
    xs = np.arange(n)
    _label(fig, LEFT, .499, 'Final distance to goal', 18, bold=True)
    _label(fig, .55, .499, f'{n} matched layouts', 12.5, SOFT, align='right')
    ax = _axes(fig, [.091, .164, .46, .286])
    ax.set_xlim(-.55, n-.45)
    ax.set_xticks(xs, [f"{row['case']:02d}" for row in cases])
    ax.set_xlabel('Layout', fontsize=12.3, color=SOFT, labelpad=7)
    ax.set_ylabel('XY error (mm)', fontsize=12.3, color=INK, labelpad=8)
    ax.tick_params(labelsize=11.7)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    left, mean_x, count_x = .588, .786, .873
    _label(fig, left, .499, 'Controller comparison', 18, bold=True)
    _label(fig, left, .444, 'Policy', 11.8, SOFT)
    for pos, name in [(mean_x, 'Mean'), (count_x, '≤ 10 mm'), (RIGHT, 'Mass MAE')]:
        _label(fig, pos, .444, name, 11.8, SOFT, align='right')
    _line(fig, left, .421, RIGHT)
    for j, (mode, name, color) in enumerate(POLICIES):
        summary = scores[mode]
        values = np.array([case[mode]['final_mm'] for case in cases])
        if (not np.isfinite(values).all() or values.min() < 0
                or not np.isclose(values.mean(), summary['mean_final_mm'])
                or int((values <= 10).sum()) != summary['within_10_mm']):
            raise ValueError(f'Inconsistent distance summary for {mode}')
        ax.bar(xs+(j-1.5)*.201, values, width=.182, color=color)
        y = .389-j*.054
        fig.add_artist(Rectangle((left, y-.007), .009, .014, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none'))
        _label(fig, left+.016, y, name, 12.6, color, bold=True)
        _label(fig, mean_x, y, f'{values.mean():.2f} mm', 12.4, INK, True, 'right')
        _label(fig, count_x, y, f"{summary['within_10_mm']} / {n}", 12.4, INK, align='right')
        mass = summary['mass_mae_kg']
        _label(fig, RIGHT, y, '—' if mass is None else f'{1000*mass:.1f} g', 12.4, INK, align='right')
    ax.set_ylim(0, max(.1, ax.get_ylim()[1]*1.04))
    _line(fig, left, .197, RIGHT)
    pair = scores['paired']['blind_vs_risk']
    gain = pair['improvement_mm']
    low, high = pair['ci95_mm']
    _label(fig, left, .161, 'Blind minus risk-aware', 12.1, bold=True)
    _label(fig, RIGHT, .161, f'{gain:+.2f} mm mean difference', 12.1, align='right')
    _label(fig, left, .117, f"Risk-aware closer in {pair['wins']} of {n}", 11.7, SOFT)
    _label(fig, RIGHT, .117, f'95% CI   [{low:.2f}, {high:.2f}] mm', 11.7, SOFT, align='right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    cases = scores['cases']
    if not cases or [row['case'] for row in cases] != list(range(scores['layouts'])):
        raise ValueError('Expected a complete sequence of paired layouts')
    fig = plt.figure(figsize=(16, 10.2), facecolor=PAPER)
    try:
        _label(fig, LEFT, .951, 'Franka pushes an object of unknown mass', 25, bold=True)
        _label(fig, RIGHT, .951, 'ISAAC SIM    /    RGB-D + CONTACT', 12.1, RUST, True, 'right')
        _line(fig, LEFT, .904, RIGHT)
        _sequence(fig, root, cases)
        _line(fig, LEFT, .548, RIGHT)
        _comparison(fig, scores)
        _line(fig, LEFT, .075, RIGHT)
        _label(fig, LEFT, .036, 'Distance is measured from the yellow piece’s center to the goal.', 11.5, SOFT)
        _label(fig, RIGHT, .036, 'Mass MAE is the mean absolute error after the first push.', 11.5, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
