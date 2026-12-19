"""Franka camera evidence, joint success regions and timing for the V35–36 primary study."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose_lab.geometry import FLOOR, HEIGHT
from tools.spatial_figure import LEFT, RIGHT, _project, _sequence, _swatch, _value
from tools.pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


POLICIES = [('v34', 'V34', '#24699b'), ('reach', 'Reach', RUST),
            ('value', 'Value', PURPLE), ('full', 'Full', GREEN)]


def _camera(fig, root, row):
    """Show the first low-friction trial even when the policy stops early or misses."""
    caption = 'Cross = goal. Arrow = next command. Outline = forecast from the preceding frame.'
    _sequence(fig, root, row, mode='full', label='Full', caption=caption)
    with np.load(root/'robot/low/full-000.npz', allow_pickle=False) as data:
        K, T = data['K'], data['T']
        actions = data['actions']
    for ax, cmd in zip(fig.axes, actions):
        xyz = np.column_stack((cmd[:4].reshape(2, 2), [FLOOR+HEIGHT/2]*2))
        start, end = _project(xyz, K, T)
        for color, width, scale in [('white', 4.0, 18), (INK, 2.0, 15)]:
            ax.annotate('', xy=end, xytext=start, annotation_clip=False,
                        arrowprops=dict(arrowstyle='-|>', lw=width, color=color,
                                        mutation_scale=scale, shrinkA=0, shrinkB=0), clip_on=True)


def _points(fig, scores):
    """Use one shared coordinate system for all four policies."""
    rows = scores['cases']
    values = {m: np.array([(r[m]['final_mm'], r[m]['max_endpoint_mm']) for r in rows])
              for m, _, _ in POLICIES}
    if not np.isfinite(list(values.values())).all() or np.min(list(values.values())) < 0.:
        raise ValueError('Bad goal or displacement errors')
    xmax, ymax = np.maximum([25., 30.], np.max(list(values.values()), axis=(0, 1))*1.10)
    _label(fig, LEFT, .556, 'Which pushes met both limits?', 17.8, bold=True)
    _label(fig, RIGHT, .556, 'One point per layout. Circles show low friction, triangles high friction.',
           12.4, SOFT, align='right')
    for j, (m, name, color) in enumerate(POLICIES):
        x0 = .061+j*.236
        xy = values[m]
        hit = (xy[:, 0] <= 10.) & (xy[:, 1] <= 20.)
        if (int(hit.sum()) != scores[m]['within_10_mm_and_limit']
                or int((xy[:, 1] > 20.).sum()) != scores[m]['endpoint_violations']):
            raise ValueError(f'Invalid joint success count for {m}')
        np.testing.assert_allclose(xy.mean(0), [scores[m]['mean_final_mm'], scores[m]['mean_max_endpoint_mm']])
        _swatch(fig, x0, .509, name, color)
        _label(fig, x0+.194, .509, f'{hit.sum()} / 12', 12.4, color, True, 'right')
        ax = _axes(fig, [x0, .293, .194, .182])
        ax.add_patch(Rectangle((0., 0.), 10., 20., color='#b9e6d1', lw=0., zorder=0))
        for bound, draw in [(10., ax.axvline), (20., ax.axhline)]:
            draw(bound, color=SOFT, ls=(0, (3, 3)), lw=1.)
        for marker, group in [('o', xy[:6]), ('^', xy[6:])]:
            ax.scatter(*group.T, c=color, edgecolors=PAPER, s=72, lw=.75, marker=marker, alpha=.79, zorder=4)
        ax.set_xlim(-.035*xmax, xmax)
        ax.set_ylim(-.045*ymax, ymax)
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    _label(fig, LEFT, .239, 'Horizontal = final target error (mm). Vertical = largest neighbor displacement at push endpoints (mm).',
           11.8, SOFT)
    _label(fig, RIGHT, .239, 'Green area meets both limits (10 mm, 20 mm).', 11.8, GREEN, True, 'right')


def _summary(fig, scores):
    _label(fig, LEFT, .194, 'Policy', 12.1, SOFT)
    cols = [(.194, 'Mean miss'), (.303, 'Mean drift'), (.405, 'Oblique'), (.483, 'Side'),
            (.580, 'Detours'), (.671, '≤ 200 ms'), (.766, 'Median'), (.862, 'P95'), (RIGHT, 'Max')]
    for x, name in cols:
        _label(fig, x, .194, name, 12.1, SOFT, align='right')
    _line(fig, LEFT, .174, RIGHT)
    for i, (m, name, color) in enumerate(POLICIES):
        y = .153-.030*i
        _swatch(fig, LEFT, y, name, color)
        trial = scores[m]
        timing = trial['search_timing']
        times = [s['planning_ms'] for r in scores['cases'] for s in r[m]['sensors'] if 'reach' in s]
        if (len(times) != timing['decisions'] or any(t <= 0. for t in times)
                or sum(t <= scores['deadline_ms'] for t in times) != timing['within_200_ms']):
            raise ValueError(f'Invalid timing for {m}')
        if times:
            np.testing.assert_allclose(np.percentile(times, [50, 95, 100]),
                                       [timing['median_ms'], timing['p95_ms'], timing['max_ms']])
        reach = trial['reach']
        numbers = reach.get('primitive', {})
        count = lambda key: str(numbers.get(key, 0))
        detours = str(reach.get('routes', {}).get('detour', 0)) if m != 'v34' else '—'
        data = [_value(trial['mean_final_mm'], ' mm'), _value(trial['mean_max_endpoint_mm'], ' mm'),
                count('oblique'), count('side'), detours,
                f"{timing['within_200_ms']} / {timing['decisions']}",
                *[_value(timing[k], ' ms') for k in ('median_ms', 'p95_ms', 'max_ms')]]
        for (x, _), text in zip(cols, data):
            _label(fig, x, y, text, 12.5, INK, align='right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    rows = scores['cases']
    if (scores['confirm'] or scores['deadline_ms'] != 200. or scores['limit_mm'] != 20.
            or scores['layouts'] != 12 or [(r['split'], r['source_case']) for r in rows]
            != [(s, i) for s in ('low', 'high') for i in range(6)]):
        raise ValueError('Expected twelve primary layouts in cohort order')
    fig = plt.figure(figsize=(18, 13.1), facecolor=PAPER)
    try:
        _label(fig, LEFT, .951, 'Franka plans around neighboring objects', 24.1, bold=True)
        _label(fig, RIGHT, .951, 'V35–36    /    ISAAC SIM    /    48 TRIALS', 12.2, RUST, True, 'right')
        _line(fig, LEFT, .907, RIGHT)
        _camera(fig, root, rows[0])
        _line(fig, LEFT, .593, RIGHT)
        _points(fig, scores)
        _line(fig, LEFT, .215, RIGHT)
        _summary(fig, scores)
        _line(fig, LEFT, .043, RIGHT)
        _label(fig, LEFT, .021, 'Direction counts use post-probe commands. Detours count planned two-push routes.',
               11.3, SOFT)
        _label(fig, RIGHT, .021, 'Search times exclude initialization, sensing, probes, stops and actuation.',
               11.3, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
