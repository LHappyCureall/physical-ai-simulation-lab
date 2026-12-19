"""V30 planning speed and measured outcomes with RGB-D forecast overlays."""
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


POLICIES = [('cpu', 'CPU joint', RUST), ('target', 'GPU target', '#24699b'),
            ('gpu', 'GPU joint', PURPLE), ('adjoint', 'Adjoint', GREEN)]


def _charts(fig, scores):
    rows = scores['cases']
    limit = scores['limit_mm']
    labels = [f"{r['split'][0].upper()}{r['source_case']:02d}" for r in rows]
    _label(fig, LEFT, .557, '12 layouts with up to three pushes', 17.8, bold=True)
    for i, (_, name, color) in enumerate(POLICIES):
        _swatch(fig, .50+.123*i, .557, name, color)
    for start, key, title, threshold in [
            (.061, 'final_mm', 'Final target distance (mm)', 10.),
            (.548, 'peak_mm', 'Peak neighbor displacement at 240 Hz (mm)', limit)]:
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
                    or (key != 'final_mm' and (values > limit).sum() != m['peak_violations'])):
                raise ValueError(f'Inconsistent {mode} summary for {key}')
            xs = np.arange(len(values))+(i-1.5)*.202
            ax.bar(xs, values, .175, color=color)
            early = np.array([r[mode]['strokes'] < scores['stroke_budget'] for r in rows])
            if key == 'final_mm' and early.any():
                ax.plot(xs[early], values[early], marker='o', color=color,
                        markeredgecolor=PAPER, ms=7, lw=0, zorder=5)
        ax.axhline(threshold, color=INK, lw=1.3, ls=(0, (4, 4)), zorder=4)
        ax.set_ylim(0., max(1.15*threshold, ax.get_ylim()[1]*1.05))
    mu = [r['target_friction'] for r in rows[::6]]
    _label(fig, .061, .243, f'L   Low friction  μ = {mu[0]:.3f}       H   High friction  μ = {mu[1]:.3f}',
           11.6, SOFT)
    _label(fig, .548, .243, f'Dots mark early stops. Dashed lines mark the 10 mm and {limit:g} mm limits.',
           11.6, SOFT)


def _summary(fig, scores):
    _label(fig, LEFT, .194, 'Policy', 12.1, SOFT)
    columns = [(.235, 'Mean error'), (.337, 'Mean peak'), (.447, 'Goal ≤ 10 mm'),
               (.563, 'Peak > 20 mm'), (.652, 'Success'), (.747, 'Early stops'),
               (.854, 'First call'), (RIGHT, 'Warm calls')]
    for x, name in columns:
        _label(fig, x, .194, name, 12.1, SOFT, align='right')
    _line(fig, LEFT, .174, RIGHT)
    for i, (mode, name, color) in enumerate(POLICIES):
        y = .153-.030*i
        _swatch(fig, LEFT, y, name, color)
        m = scores[mode]
        trials = [r[mode] for r in scores['cases']]
        both = sum(r['final_mm'] <= 10 and r['max_endpoint_mm'] <= scores['limit_mm'] for r in trials)
        early = sum(r['strokes'] < scores['stroke_budget'] for r in trials)
        if (both != m['within_10_mm_and_limit'] or early != 12-m['completed_three']
                or sum(r['strokes'] for r in trials) != m['strokes']):
            raise ValueError(f'Invalid success or early stop count for {mode}')
        timing = [m[k+'_postprobe_timing']['median_ms'] for k in ('first', 'warm')]
        fields = [_value(m['mean_final_mm'], ' mm'), _value(m['mean_peak_mm'], ' mm'),
                  f"{m['within_10_mm']} / 12", f"{m['peak_violations']} / 12",
                  f"{both} / 12", f"{early} / 12", *[_value(t, ' ms') for t in timing]]
        for (x, _), text in zip(columns, fields):
            _label(fig, x, y, text, 12.5, INK, align='right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    rows = scores['cases']
    if (scores['limit_mm'] != 20. or scores['layouts'] != 12 or [(r['split'], r['source_case']) for r in rows]
            != [(s, i) for s in ('low', 'high') for i in range(6)]):
        raise ValueError('Expected twelve V30 layouts in cohort order')
    fig = plt.figure(figsize=(18, 13.1), facecolor=PAPER)
    try:
        _label(fig, LEFT, .951, 'Franka push planning with gradient refinement', 24.1, bold=True)
        _label(fig, RIGHT, .951, 'V30    /    ISAAC SIM    /    48 TRIALS', 12.2, RUST, True, 'right')
        _line(fig, LEFT, .907, RIGHT)
        updates = scores['adjoint']['optimization']
        refined, count = updates['accepted'], updates['decisions']
        _sequence(fig, root, rows[0], mode='adjoint', label='Adjoint',
                  caption=f'Outline = predicted pose. Cross = goal. Refinement accepted in {refined}/{count} decisions overall.')
        _line(fig, LEFT, .593, RIGHT)
        _charts(fig, scores)
        _line(fig, LEFT, .219, RIGHT)
        _summary(fig, scores)
        _line(fig, LEFT, .043, RIGHT)
        _label(fig, LEFT, .021, 'Success requires final error ≤ 10 mm and drift ≤ 20 mm at each push endpoint.',
               11.3, SOFT)
        _label(fig, RIGHT, .021, 'Medians after the probe. First calls are per horizon and cohort.',
               11.3, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
