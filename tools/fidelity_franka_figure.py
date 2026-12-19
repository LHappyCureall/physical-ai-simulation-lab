"""V34 search deadlines and measured outcomes with RGB-D forecast overlays."""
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
from matplotlib.ticker import MaxNLocator, NullLocator


POLICIES = [('fast', 'Fast', '#24699b'), ('fixed', 'Fixed', RUST),
            ('adaptive', 'Adaptive', PURPLE), ('full', 'Full', GREEN)]


def _charts(fig, scores):
    rows = scores['cases']
    labels = [f"{r['split'][0].upper()}{r['source_case']:02d}" for r in rows]
    _label(fig, LEFT, .557, '12 layouts with up to three pushes', 17.8, bold=True)
    for i, (_, name, color) in enumerate(POLICIES):
        _swatch(fig, .524+.118*i, .557, name, color)
    _label(fig, .061, .501, 'Final target distance (mm)', 14.2, bold=True)
    left = _axes(fig, [.061, .296, .442, .165])
    left.set_xticks(np.arange(len(labels)), labels)
    left.set_xlim(-.5, len(labels)-.5)
    left.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    left.axvline(5.5, color=SOFT, lw=1, ls=':')
    _label(fig, .565, .501, 'Time per search (ms, log scale)', 14.2, bold=True)
    right = _axes(fig, [.58, .296, .373, .165])
    right.set_xscale('log')
    right.xaxis.set_minor_locator(NullLocator())
    right.set_yticks(np.arange(len(POLICIES)), [name for _, name, _ in POLICIES])
    right.set_ylim(len(POLICIES)-.5, -.5)
    limits = [100., 400.]
    stopped = 0
    for i, (mode, _, color) in enumerate(POLICIES):
        values = np.array([r[mode]['final_mm'] for r in rows])
        if not np.isclose(scores[mode]['mean_final_mm'], values.mean()):
            raise ValueError(f'Inconsistent goal distances for {mode}')
        xs = np.arange(len(values))+(i-1.5)*.202
        left.bar(xs, values, .175, color=color)
        early = np.array([r[mode]['strokes'] < scores['stroke_budget'] for r in rows])
        if early.any():
            stopped += int(early.sum())
            left.plot(xs[early], values[early], marker='o', color=color, markeredgecolor=PAPER, ms=7, lw=0)
        timing = scores[mode]['search_timing']
        ticks = [s['planning_ms'] for r in rows for s in r[mode]['sensors'] if 'coupled' in s]
        if (len(ticks) != timing['decisions'] or any(t <= 0. for t in ticks)
                or sum(t <= scores['deadline_ms'] for t in ticks) != timing['within_200_ms']):
            raise ValueError(f'Inconsistent search sample for {mode}')
        if ticks:
            limits.extend(ticks)
            np.testing.assert_allclose(np.percentile(ticks, [50, 95, 100]),
                                       [timing['median_ms'], timing['p95_ms'], timing['max_ms']])
            right.scatter(ticks, np.full(len(ticks), i), color=color, s=52, alpha=.48, zorder=3)
            right.plot(timing['median_ms'], i, marker='|', color=INK, ms=17, mew=2, zorder=4)
    left.axhline(10., color=INK, lw=1.3, ls=(0, (4, 4)), zorder=4)
    left.set_ylim(0., max(11.5, left.get_ylim()[1]*1.05))
    right.axvline(scores['deadline_ms'], color=INK, lw=1.3, ls=(0, (4, 4)))
    lo, hi = min(limits)*.78, max(limits)*1.25
    marks = [a*10.**k for k in range(-2, 6) for a in (1, 2, 5) if lo <= a*10.**k <= hi]
    right.set_xticks(marks, [f'{t:g}' for t in marks])
    right.set_xlim(lo, hi)
    note = f'Dots mark {stopped} early stops.' if stopped else 'All trials used three pushes.'
    _label(fig, .061, .243, 'L and H indicate low and high friction. '+note, 11.6, SOFT)
    _label(fig, .565, .243, 'Each dot is a search. Bars show medians. The deadline is 200 ms.', 11.6, SOFT)


def _summary(fig, scores):
    _label(fig, LEFT, .194, 'Policy', 12.1, SOFT)
    columns = [(.219, 'Mean error'), (.305, 'Success'), (.414, 'Peak > 20 mm'),
               (.510, '≤ 200 ms'), (.598, 'Median'), (.692, 'P95'),
               (.786, 'Maximum'), (RIGHT, 'XY RMS, forecast / actual')]
    for x, name in columns:
        _label(fig, x, .194, name, 12.1, SOFT, align='right')
    _line(fig, LEFT, .174, RIGHT)
    for i, (mode, name, color) in enumerate(POLICIES):
        y = .153-.030*i
        _swatch(fig, LEFT, y, name, color)
        m = scores[mode]
        trials = [r[mode] for r in scores['cases']]
        both = sum(r['final_mm'] <= 10 and r['max_endpoint_mm'] <= scores['limit_mm'] for r in trials)
        breaches = sum(r['peak_mm'] > scores['limit_mm'] for r in trials)
        if both != m['within_10_mm_and_limit'] or breaches != m['peak_violations']:
            raise ValueError(f'Invalid success or peak count for {mode}')
        timing, cal = m['search_timing'], m['after_probe_calibration']
        rms = (f"{cal['predicted_rms_mm']:.2f} / {cal['observed_rms_mm']:.2f} mm" if cal['strokes'] else '—')
        fields = [_value(m['mean_final_mm'], ' mm'), f'{both} / 12', f'{breaches} / 12',
                  f"{timing['within_200_ms']} / {timing['decisions']}",
                  *[_value(timing[k], ' ms') for k in ('median_ms', 'p95_ms', 'max_ms')], rms]
        for (x, _), text in zip(columns, fields):
            _label(fig, x, y, text, 12.5, INK, align='right')


def plot(root):
    root = Path(root)
    scores = json.loads((root/'scores/robot.json').read_text(encoding='utf8'))
    rows = scores['cases']
    if (scores['deadline_ms'] != 200. or scores['limit_mm'] != 20. or scores['layouts'] != 12 or [(r['split'], r['source_case']) for r in rows]
            != [(s, i) for s in ('low', 'high') for i in range(6)]):
        raise ValueError('Expected twelve V34 layouts in cohort order')
    fig = plt.figure(figsize=(18, 13.1), facecolor=PAPER)
    try:
        _label(fig, LEFT, .951, 'Franka checks candidate pushes in 3D', 24.1, bold=True)
        _label(fig, RIGHT, .951, 'V34    /    ISAAC SIM    /    48 TRIALS', 12.2, RUST, True, 'right')
        _line(fig, LEFT, .907, RIGHT)
        vision = scores['vision']
        caption = 'Outline = forecast. Cross = goal.'
        if vision['valid']:
            caption += (f" Mean RGB-D error {vision['mean_xyz_mm']:.2f} mm, "
                        f"{vision['mean_angle_deg']:.2f}° across {vision['valid']}/{vision['total']} poses.")
        _sequence(fig, root, rows[0], mode='full', label='Full', caption=caption)
        _line(fig, LEFT, .593, RIGHT)
        _charts(fig, scores)
        _line(fig, LEFT, .219, RIGHT)
        _summary(fig, scores)
        _line(fig, LEFT, .043, RIGHT)
        _label(fig, LEFT, .021, 'Success requires final error ≤ 10 mm and drift ≤ 20 mm at each push endpoint.',
               11.3, SOFT)
        _label(fig, RIGHT, .021, 'Search timing excludes graph setup, sensing, probes, stops and actuation.',
               11.3, SOFT, align='right')
        fig.savefig(root/'franka.png', dpi=135)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
