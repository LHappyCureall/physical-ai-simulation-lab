"""Render the V20 paired Franka tests, online estimates and guard policy failures."""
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
    ('legacy', 'Legacy', RUST),
    ('fixed', 'Fixed', '#24699b'),
    ('active', 'Active', PURPLE),
    ('guard', 'Guard', GREEN),
)


def _name(row):
    return f"{row['split'][0].upper()}{row['source_case']:02d}"


def _frames(fig, root, row):
    """Use the first low-friction layout, regardless of how the guard performed."""
    path = root/'robot'/row['split']/f"guard-{row['source_case']:03d}.npz"
    with np.load(path, allow_pickle=False) as z:
        images = z['rgb']
        goal = z['goal']
        projected = z['K'] @ (z['T'][:3, :3].T @ (np.r_[goal, .10]-z['T'][:3, 3]))
        u, v = projected[:2]/projected[2]
        xy = z['state'][z['ticks'], 0, :2]
        errors = 1000*np.linalg.norm(xy-goal, axis=1)
    np.testing.assert_allclose(errors, row['guard']['distance_mm'], atol=1.e-4)
    if (images.shape != (row['guard']['strokes']+1, 360, 640, 3) or len(images) != len(errors)
            or len(images) > 4 or not (8 <= u < 468 and 39 <= v < 321)):
        raise ValueError('Unexpected camera sequence or target position')
    description = f"Guard   /   Layout {_name(row)}   /   {1000*row['target_mass_kg']:.1f} g target"
    _label(fig, LEFT, .865, description, 14.6, bold=True)
    _label(fig, RIGHT, .865, 'Overhead RGB frames   ·   The cross marks the goal', 12.5, SOFT, align='right')
    gap = .012
    width = (RIGHT-LEFT-3*gap)/4
    height = width*fig.get_figwidth()/fig.get_figheight()*282/460
    start = LEFT+(4-len(images))*(width+gap)/2
    for k, (image, distance) in enumerate(zip(images, errors)):
        left = start+k*(width+gap)
        ax = fig.add_axes([left, .645, width, height])
        ax.imshow(image)
        ax.set(xlim=(7.5, 467.5), ylim=(320.5, 38.5))
        for color, size, weight in [(INK, 14, 4), ('white', 12, 2)]:
            ax.plot(u, v, marker='+', ms=size, mew=weight, mec=color)
        ax.axis('off')
        label = 'Start' if not k else f'After push {k}'
        _label(fig, left, .620, label, 13.4, bold=True)
        _label(fig, left+width, .620, f'{distance:.2f} mm', 13.5, GREEN, True, 'right')


def _errors(row, field, scale, precision):
    values = [item[field] for item in (row, row['after_second'])]
    return ' → '.join('—' if v is None else f'{scale*v:.{precision}f}' for v in values)


def _comparison(fig, scores):
    rows = scores['cases']
    idx = np.arange(len(rows))
    _label(fig, LEFT, .548, 'Final distance to goal', 17.8, bold=True)
    left, end = .084, .480
    ax = _axes(fig, [left, .297, end-left, .169])
    ax.set_xlim(-.5, 11.5)
    ax.set_xticks(idx, [_name(row) for row in rows])
    ax.set_ylabel('XY error (mm)', fontsize=12.6, color=INK, labelpad=8)
    ax.tick_params(labelsize=11.6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.axvline(5.5, color=SOFT, lw=1, ls=(0, (3, 3)))
    for j, name in enumerate(('Low', 'High')):
        mu = rows[6*j]['target_friction']
        _label(fig, left+(end-left)*(.25+.5*j), .494, f'{name} friction   μ = {mu:.3f}',
               12.6, SOFT, True, 'center')

    x, mean, count, mass, friction = .512, .655, .728, .833, RIGHT
    _label(fig, x, .548, 'Goal and property errors', 17.8, bold=True)
    _label(fig, x, .494, 'Policy', 12, SOFT)
    for pos, label in [(mean, 'Mean'), (count, '≤ 10 mm'), (mass, 'Mass (g)'), (friction, 'Friction')]:
        _label(fig, pos, .494, label, 12, SOFT, align='right')
    _line(fig, x, .473, RIGHT)
    for k, (mode, name, color) in enumerate(POLICIES):
        summary = scores[mode]
        values = np.asarray([row[mode]['final_mm'] for row in rows], float)
        if (not np.isfinite(values).all() or values.min() < 0
                or not np.isclose(values.mean(), summary['mean_final_mm'])
                or (values <= 10).sum() != summary['within_10_mm']):
            raise ValueError(f'Inconsistent distance summary for {mode}')
        ax.bar(idx+(k-1.5)*.203, values, .178, color=color)
        y = .444-k*.043
        fig.add_artist(Rectangle((x, y-.006), .009, .012, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none'))
        _label(fig, x+.016, y, name, 12.7, color, True)
        _label(fig, mean, y, f'{values.mean():.2f} mm', 12.4, INK, True, 'right')
        _label(fig, count, y, f"{summary['within_10_mm']} / 12", 12.4, INK, align='right')
        _label(fig, mass, y, _errors(summary, 'mass_mae_kg', 1000, 1), 12.4, INK, align='right')
        _label(fig, friction, y, _errors(summary, 'friction_mae', 1, 3), 12.4, INK, align='right')
    ax.set_ylim(0, max(.1, ax.get_ylim()[1]*1.05))
    _line(fig, x, .291, RIGHT)
    _label(fig, x, .264, 'Mass and friction show mean absolute error after push 1 → push 2.', 11.6, SOFT)


def _pairs(fig, scores):
    rows = scores['cases']
    _label(fig, LEFT, .200, 'Guard compared with', 14.5, bold=True)
    for x, name in ((.268, 'Closer'), (.360, 'Farther'), (.436, 'Tied'), (.572, 'Loss > 5 mm'),
                    (.744, 'Largest loss'), (RIGHT, 'Mean gain in mm  [95% CI]')):
        _label(fig, x, .200, name, 12.2, SOFT, align='right')
    _line(fig, LEFT, .176, RIGHT)
    for k, (mode, name, color) in enumerate((POLICIES[0], POLICIES[2])):
        y = .146-k*.047
        pair = scores['paired'][mode+'_vs_guard']
        gains = np.array([r[mode]['final_mm']-r['guard']['final_mm'] for r in rows])
        np.testing.assert_allclose(gains.mean(), pair['improvement_mm'])
        _label(fig, LEFT, y, name, 13, color, True)
        for x, key in ((.268, 'wins'), (.360, 'losses'), (.436, 'ties'), (.572, 'losses_over_5mm')):
            _label(fig, x, y, str(pair[key]), 13, INK, align='right')
        worst = gains.argmin()
        loss = f"{-gains[worst]:.2f} mm  ·  {_name(rows[worst])}" if gains[worst] < 0 else '—'
        _label(fig, .744, y, loss, 12.7, INK, align='right')
        lo, hi = pair['ci95_mm']
        _label(fig, RIGHT, y, f'{gains.mean():+.2f}   [{lo:.2f}, {hi:.2f}]', 12.7, INK, True, 'right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    cases = scores['cases']
    if (scores['layouts'] != 12 or [(r['split'], r['source_case']) for r in cases]
            != [(s, i) for s in ('low', 'high') for i in range(6)]):
        raise ValueError('Expected all twelve V20 layouts in cohort order')
    fig = plt.figure(figsize=(17, 12.25), facecolor=PAPER)
    try:
        _label(fig, LEFT, .950, 'Franka estimates mass and friction as it pushes', 24.5, bold=True)
        _label(fig, RIGHT, .950, 'V20    /    ISAAC SIM    /    48 TRIALS', 12.2, RUST, True, 'right')
        _line(fig, LEFT, .905, RIGHT)
        _frames(fig, root, cases[0])
        _line(fig, LEFT, .589, RIGHT)
        _comparison(fig, scores)
        _line(fig, LEFT, .235, RIGHT)
        _pairs(fig, scores)
        _line(fig, LEFT, .068, RIGHT)
        _label(fig, LEFT, .034, 'Distance is measured from the yellow piece’s center to the goal.', 11.7, SOFT)
        _label(fig, RIGHT, .034, 'Positive gain means Guard finished closer on average.', 11.7, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
