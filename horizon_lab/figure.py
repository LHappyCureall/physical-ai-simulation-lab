"""Render the audited V40 matched study, full-policy outcomes and planning latency."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from tools.pose_figure import GREEN, INK, PAPER, PURPLE, RULE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


POLICIES = (('v38', 'V38'), ('short', 'One step'), ('physics', 'Physics'), ('full', 'V40 Full'))
TYPES = (('Pass', GREEN, 'o'), ('Target miss only', '#316eaa', 's'),
         ('Drift breach only', RUST, '^'), ('Both limits exceeded', PURPLE, 'D'))
LEFT, MID, RIGHT = .040, .544, .960


def _outcomes(rows):
    miss, drift, endpoint = np.array([[r[k] for k in ('final_mm', 'peak_mm', 'max_endpoint_mm')]
                                      for r in rows]).T
    if (not np.isfinite([miss, drift, endpoint]).all() or np.any(miss < 0)
            or np.any(endpoint < 0) or np.any(drift < endpoint)):
        raise ValueError('Invalid joint outcomes')
    group = (miss > 10.).astype(int)+2*(drift > 20.).astype(int)
    np.testing.assert_array_equal(group == 0, [r['success'] for r in rows])
    np.testing.assert_array_equal((miss <= 10.) & (endpoint <= 20.),
                                  [r['endpoint_success'] for r in rows])
    return miss, drift, endpoint, group


def _header(fig):
    _label(fig, LEFT, .947, 'PHYSICAL AI SIMULATION LAB     /     V40', 12, GREEN, True)
    _label(fig, RIGHT, .947, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback', 12, SOFT, align='right')
    _label(fig, LEFT, .878, 'Can Franka place the target and protect both neighbors?', 25.5, bold=True)
    _label(fig, LEFT, .827, 'Up to five pushes including the probe. Pass if the final miss is ≤10 mm '
           'and each neighbor stays within 20 mm of reset at every 240 Hz tick.', 12.3, SOFT)
    _line(fig, LEFT, .792, RIGHT, INK, 1.2)


def _scatter(fig, rows, summary):
    x, y, endpoint, group = _outcomes(rows)
    n = len(rows)
    passed, end_pass = int((group == 0).sum()), int(((x <= 10.) & (endpoint <= 20.)).sum())
    if (n, passed, end_pass) != (summary['trials'], summary['successes'], summary['endpoint_successes']):
        raise ValueError('Physical outcomes differ from summary')
    _label(fig, LEFT, .747, 'A    Full policy', 17, bold=True)
    _label(fig, .492, .747, f'{passed} / {n} passed', 16, GREEN, True, 'right')
    _label(fig, LEFT, .703, '12 paired layouts and 96 additional layouts, one point each', 11.5, SOFT)
    ax = _axes(fig, [.088, .307, .402, .353])
    ax.grid(axis='x', color=RULE, lw=.8, alpha=.65)
    ax.add_patch(Rectangle((0., 0.), 10., 20., color='#d2ebdf', lw=0., zorder=0))
    for value, draw in [(10., ax.axvline), (20., ax.axhline)]:
        draw(value, color=SOFT, lw=1.25, ls=(0, (4, 3)))
    # Keep the extreme misses on the same linear axes as the success region.
    ax.set_xlim(-.015*max(30., x.max()), max(30., 1.055*x.max()))
    ax.set_ylim(-.02*max(33., y.max()), max(33., 1.065*y.max()))
    ax.set_xlabel('Final target miss  (mm)', fontsize=12, color=INK, labelpad=6)
    ax.set_ylabel('Peak neighbor displacement  (mm)', fontsize=12, color=INK, labelpad=6)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    for i, (name, color, marker) in enumerate(TYPES):
        use = group == i
        ax.scatter(x[use], y[use], s=67, marker=marker, color=color, ec=PAPER, lw=.85, alpha=.80, zorder=3)
        a = LEFT+.23*(i % 2)
        b = .198-.042*(i//2)
        ax.scatter(a+.005, b, s=72, marker=marker, color=color, transform=fig.transFigure, clip_on=False)
        _label(fig, a+.019, b, name, 12.5, INK)
        _label(fig, a+.19, b, str(int(use.sum())), 13, color, True, 'right')
    _line(fig, LEFT, .125, .490)
    _label(fig, LEFT, .092, f'Endpoint checks alone would pass {end_pass}/{n} layouts.', 12, INK, True)
    cross = summary['transverse_over_10_mm']
    _label(fig, LEFT, .054, f'Layouts with >10 mm lateral error relative to the goal line    {cross}/{n}', 11.2, SOFT)


def _matrix(fig, study):
    rows = sorted(study['cases'], key=lambda r: (r['split'] == 'high', r['case']))
    if [(r['split'], r['case']) for r in rows] != [(s, i) for s in ('low', 'high') for i in range(6)]:
        raise ValueError('Expected the twelve matched layouts')
    _label(fig, MID, .747, 'B    Matched controls', 17, bold=True)
    _label(fig, MID, .703, 'Each column uses one reset across all four policies.', 11.5, SOFT)
    ax = fig.add_axes([.643, .468, .266, .180])
    ax.axis('off')
    ax.set_xlim(-.6, 11.6)
    ax.set_ylim(3.5, -.5)
    ax.axhspan(2.50, 3.5, xmin=-.37, xmax=1.19, facecolor='#e2ece2', clip_on=False)
    ax.axvline(5.5, color=RULE, lw=1.5)
    for center, name in ((2.5, 'Low friction'), (8.5, 'High friction'), (13, 'Pass')):
        ax.text(center, -1., name, color=SOFT, fontsize=11.5, ha='center', va='center')
    for j, (key, name) in enumerate(POLICIES):
        categories = _outcomes([row[key] for row in rows])[3]
        count = int((categories == 0).sum())
        if count != study[key]['successes']:
            raise ValueError(f'Mismatched paired count for {key}')
        for i, (_, color, marker) in enumerate(TYPES):
            loc = np.flatnonzero(categories == i)
            ax.scatter(loc, np.full(len(loc), j), color=color, marker=marker, s=79)
        strong = key == 'full'
        style = dict(color=GREEN if strong else INK, weight='bold' if strong else 'normal',
                     fontsize=12.2, va='center')
        ax.text(-5., j, name, ha='left', **style)
        ax.text(13., j, f'{count}/12', ha='center', **style)
    exact = study['paired']['v38_vs_full']
    _label(fig, MID, .431, f'Full vs V38    {exact["gained"]} gained    {exact["lost"]} lost'
           f'      McNemar p = {exact["exact_mcnemar_p"]:.3g}', 11.5, SOFT)
    _line(fig, MID, .389, RIGHT)


def _latency(fig, rows, timing):
    t = np.array([call['planning_ms'] for r in rows for call in r['searches']])
    if not len(t) or (len(t), int((t > 200).sum())) != (timing['decisions'], timing['over_200_ms']):
        raise ValueError('Search counts differ from summary')
    median, p95, longest = np.percentile(t, [50, 95, 100])
    np.testing.assert_allclose([median, p95, longest], [timing[k] for k in ('median_ms', 'p95_ms', 'max_ms')])
    _label(fig, MID, .344, 'C    Full policy latency', 17, bold=True)
    _label(fig, RIGHT, .344, f'{timing["within_200_ms"]}/{len(t)} ≤200 ms', 13.5,
           GREEN if longest <= 200 else RUST, True, 'right')
    _label(fig, MID, .301, f'Median  {median:.1f} ms       P95  {p95:.1f} ms       Max  {longest:.1f} ms', 11.8, INK)
    ax = _axes(fig, [.578, .135, .381, .129])
    bins = np.arange(0., max(221., longest+11.), 10.)
    counts, _ = np.histogram(t, bins)
    ax.bar(bins[:-1]+5., counts, width=9.25, color=GREEN, alpha=.87)
    ax.axvline(200., color=RUST, lw=2., ls=(0, (4, 2)))
    ax.set_xlim(0., bins[-1])
    ax.set_ylim(0., max(counts)*1.10)
    ax.set_ylabel('Searches', color=INK, fontsize=11.2)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    _label(fig, MID, .054, 'Post-probe search time (ms), excluding sensing and arm motion.', 11.2, SOFT)


def render(paired, holdout, summary, output):
    rows = [r['full'] for study in (paired, holdout) for r in study['cases']]
    if len(rows) != 108 or len(holdout['cases']) != 96:
        raise ValueError('Expected 108 Full executions')
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _header(fig)
        _scatter(fig, rows, summary['full'])
        _matrix(fig, paired)
        _latency(fig, rows, summary['full']['search'])
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    reports = [json.loads((args.root/f'scores/{name}.json').read_text(encoding='utf8'))
               for name in ('paired', 'holdout', 'summary')]
    render(*reports, args.root/'franka.png')
