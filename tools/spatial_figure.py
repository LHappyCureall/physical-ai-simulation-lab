"""Plot paired V22 Franka trials, using measured images and one-push SE(3) forecasts."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose_lab.camera import _segments
from pose_lab.geometry import CELL, FLOOR, HEIGHT
from tools.pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line


LEFT, RIGHT = .035, .965
POLICIES = (
    ('v20', 'V20 guard', RUST),
    ('neural', 'Neural', '#24699b'),
    ('spatial', 'Spatial', PURPLE),
    ('orient', 'Orient', GREEN),
)


def _project(points, K, T):
    p = (points-T[:3, 3]) @ T[:3, :3] @ K.T
    if (p[..., 2] <= 0).any() or not np.isfinite(p).all():
        raise ValueError('Nonfinite forecast or a point behind the camera')
    return p[..., :2]/p[..., 2:]


def _outline(ax, cells, predicted, K, T):
    """Project the predicted top face of the shape inferred from the canonical scan."""
    middle, normal = _segments(cells)
    half = .5*CELL*normal[:, ::-1]
    xy = np.stack([middle-half, middle+half], axis=1)
    local = np.dstack([xy, np.full(xy.shape[:2], .5*HEIGHT)])
    world = local @ Rotation.from_quat(predicted[3:]).as_matrix().T + predicted[:3]
    edges = _project(world, K, T)
    for color, lw in [('white', 2.9), ('#522060', 1.5)]:
        ax.add_collection(LineCollection(edges, colors=color, linewidths=lw, capstyle='round'))


def _sequence(fig, root, row, *, mode='orient', label='Orient', pose_key='predicted_target_pose',
              caption='The outline shows the predicted pose of the yellow piece. The cross marks the goal.'):
    """Show L00 unconditionally. Preserve early stops and missing forecasts."""
    trial = row[mode]
    folder = root/'robot/low'
    with np.load(folder/f'{mode}-000.npz', allow_pickle=False) as z:
        frames = z['rgb']
        K, T = z['K'], z['T']
        actual = z['state'][z['ticks'], 0, :7]
        xy = _project(np.r_[z['goal'], FLOOR], K, T)
        distances = 1000*np.linalg.norm(actual[:, :2]-z['goal'], axis=1)
    with np.load(folder/'scan.npz', allow_pickle=False) as z:
        cells = z['cells_0']
        np.testing.assert_array_equal(K, z['K'])
        np.testing.assert_array_equal(T, z['T'])
    np.testing.assert_allclose(distances, trial['distance_mm'], atol=1.e-4)
    if (frames.shape != (trial['strokes']+1, 360, 640, 3)
            or len(trial['sensors']) != len(frames)-1 or len(frames) > 4
            or not (8 <= xy[0] < 468 and 39 <= xy[1] < 321)):
        raise ValueError('Unexpected L00 camera sequence or goal position')

    _label(fig, LEFT, .868, f'{label}   /   Layout L00   /   Overhead RGB-D camera', 14.5, bold=True)
    _label(fig, RIGHT, .868, caption, 12, SOFT, align='right')
    gap = .012
    width = (RIGHT-LEFT-3*gap)/4
    height = width*fig.get_figwidth()/fig.get_figheight()*282/460
    start = LEFT+(4-len(frames))*(width+gap)/2
    for k, image in enumerate(frames):
        left = start+k*(width+gap)
        ax = fig.add_axes([left, .648, width, height])
        ax.imshow(image)
        ax.set(xlim=(7.5, 467.5), ylim=(320.5, 38.5))
        if k:
            sensor = trial['sensors'][k-1]
            np.testing.assert_allclose(sensor['measured_target_pose'], actual[k], atol=1.e-6)
            if pose_key in sensor:
                _outline(ax, cells, np.array(sensor[pose_key]), K, T)
        for color, size, weight in [(INK, 14, 4), ('white', 12, 2)]:
            ax.plot(*xy, marker='+', ms=size, mew=weight, mec=color)
        ax.axis('off')
        step = 'Start' if not k else f'After push {k}'
        _label(fig, left, .622, step, 13, bold=True)
        _label(fig, left+width, .622, f'{distances[k]:.2f} mm to goal', 12.8, GREEN, True, 'right')


def _swatch(fig, x, y, name, color):
    fig.add_artist(Rectangle((x, y-.006), .009, .012, transform=fig.transFigure,
                             facecolor=color, edgecolor='none'))
    _label(fig, x+.016, y, name, 12.7, color, True)


def _plots(fig, scores):
    rows = scores['cases']
    _label(fig, LEFT, .558, 'Four policies on 12 matched layouts', 17.5, bold=True)
    for j, (_, label, color) in enumerate(POLICIES):
        _swatch(fig, .536+.116*j, .558, label, color)
    specs = [
        (.061, .487, 'Final distance to goal (mm)', None),
        (.543, .724, 'Rotation error (°)', 'predicted_target_angle_deg'),
        (.784, RIGHT, '3D position error (mm)', 'predicted_target_xyz_mm'),
    ]
    for left, end, title, key in specs:
        _label(fig, left, .504, title, 14.2, bold=True)
        ax = _axes(fig, [left, .304, end-left, .160])
        labels = ([f"{r['split'][0].upper()}{r['source_case']:02d}" for r in rows]
                  if key is None else ['Push 1', 'Push 2', 'Push 3'])
        ids = np.arange(len(labels))
        ax.set_xlim(-.5, len(ids)-.5)
        ax.set_xticks(ids, labels)
        ax.tick_params(labelsize=11.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        if key is None:
            ax.axvline(5.5, color=SOFT, lw=1, ls=(0, (3, 3)))
        for j, (mode, _, color) in enumerate(POLICIES):
            info = scores[mode]
            if key is None:
                values = np.array([row[mode]['final_mm'] for row in rows])
                if (not np.isfinite(values).all() or values.min() < 0
                        or not np.isclose(values.mean(), info['mean_final_mm'])
                        or (values <= 10).sum() != info['within_10_mm']):
                    raise ValueError(f'Inconsistent goal summary for {mode}')
            else:
                values = np.asarray([p[key] for p in info['by_push']], float)
                counts = np.array([p['strokes'] for p in info['by_push']])
                if (counts.shape != (3,) or counts.sum() != info['strokes']
                        or not np.array_equal(np.isfinite(values), counts > 0)):
                    raise ValueError(f'Inconsistent forecast summary for {mode}')
            valid = np.isfinite(values)
            ax.bar(ids[valid]+(j-1.5)*.201, values[valid], .178, color=color)
        ax.set_ylim(0, max(.1, ax.get_ylim()[1]*1.04))
    friction = [r['target_friction'] for r in rows[::6]]
    _label(fig, .061, .247, f'L   Low friction   μ = {friction[0]:.3f}', 11.8, SOFT)
    _label(fig, .487, .247, f'H   High friction   μ = {friction[1]:.3f}', 11.8, SOFT, align='right')
    _label(fig, .543, .247, 'Mean forecast errors compare the predicted and measured poses after each push.',
           11.8, SOFT)


def _value(value, unit):
    return '—' if value is None else f'{value:.2f}{unit}'


def _table(fig, scores):
    _label(fig, LEFT, .199, 'Policy', 12.4, SOFT)
    columns = [(.246, 'Mean goal error'), (.345, '≤ 10 mm'), (.458, 'All · rotation'),
               (.575, 'All · position'), (.696, 'Contact pushes'), (.835, 'Contact · rotation'),
               (RIGHT, 'Contact · position')]
    for x, name in columns:
        _label(fig, x, .199, name, 12.2, SOFT, align='right')
    _line(fig, LEFT, .179, RIGHT)
    for i, (mode, name, color) in enumerate(POLICIES):
        m = scores[mode]
        hit = m['pair_contact']
        if not 0 <= hit['strokes'] <= m['strokes']:
            raise ValueError(f'Invalid target contact count for {mode}')
        y = .156-i*.033
        _swatch(fig, LEFT, y, name, color)
        values = [
            _value(m['mean_final_mm'], ' mm'), f"{m['within_10_mm']} / 12",
            _value(m['predicted_target_angle_deg'], '°'), _value(m['predicted_target_xyz_mm'], ' mm'),
            f"{hit['strokes']} / {m['strokes']}", _value(hit['predicted_target_angle_deg'], '°'),
            _value(hit['predicted_target_xyz_mm'], ' mm'),
        ]
        for (x, _), text in zip(columns, values):
            _label(fig, x, y, text, 12.6, INK, False, 'right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    rows = scores['cases']
    if (scores['layouts'] != 12 or [(r['split'], r['source_case']) for r in rows]
            != [(s, i) for s in ('low', 'high') for i in range(6)]):
        raise ValueError('Expected twelve matched V22 layouts in cohort order')
    fig = plt.figure(figsize=(18, 13.1), facecolor=PAPER)
    try:
        _label(fig, LEFT, .951, 'Franka predicts the next pose before each push', 25, bold=True)
        _label(fig, RIGHT, .951, 'V22    /    ISAAC SIM    /    48 TRIALS', 12.2, RUST, True, 'right')
        _line(fig, LEFT, .907, RIGHT)
        _sequence(fig, root, rows[0])
        _line(fig, LEFT, .593, RIGHT)
        _plots(fig, scores)
        _line(fig, LEFT, .222, RIGHT)
        _table(fig, scores)
        _line(fig, LEFT, .038, RIGHT)
        _label(fig, LEFT, .019, 'Goal error is the final XY distance from the yellow piece’s center.', 11.5, SOFT)
        _label(fig, RIGHT, .019, 'Contact errors include only pushes where the yellow piece touched a neighbor.',
               11.5, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
