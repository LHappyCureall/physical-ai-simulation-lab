"""V46 placement outcomes, signed error, independent ablations and search budget."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from pose_lab.audit import read
from refine_lab.figure import BLUE, EDGE, LEFT, MID, RIGHT, checked
from tools.pose_figure import GREEN, INK, PAPER, RULE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

POLICIES = (('v38', 'V38', BLUE), ('full', 'V46', GREEN))
ABLATIONS = (('novalue', 'No V45 correction'), ('direct', 'Direct proposals'),
             ('fixed', 'Fixed 15 Hz'), ('full', 'V46 full'))


def _outcomes(fig, rows, primary, policies=POLICIES, target=.5):
    n = len(rows)
    (baseline, before, _), (tested, after, _) = policies
    change = primary['paired'][f'{baseline}_vs_{tested}']
    _label(fig, LEFT, .758, 'A    Joint success', 16, bold=True)
    interval = '95% Wilson intervals'
    if target != .5:
        interval = f'{target:.0%} target    •    {interval}'
    _label(fig, EDGE, .758, interval, 11.7, SOFT, align='right')
    ax = _axes(fig, [.109, .601, .266, .099])
    ax.grid(False)
    ax.grid(axis='x', color=RULE)
    ax.axvline(target, ls='--', color=RUST, lw=1.5)
    ax.set(xlim=(0., 1.), ylim=(-.55, 1.55), yticks=[], xticks=np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    for j, (m, name, color) in enumerate(policies):
        count = primary[m]['successes']
        low, high = primary[m]['wilson_ci95']
        y = 1-j
        ax.plot([low, high], [y]*2, lw=4, color=color, solid_capstyle='round')
        ax.scatter([count/n], [y], s=120, lw=1.6, ec=PAPER, color=color, zorder=3)
        ax.text(-.27, y, name, fontsize=13, weight='bold', color=color, va='center')
        ax.text(1.46, y, f'{count}/{n}   {count/n:.1%}', fontsize=12, color=color,
                va='center', ha='right', weight='bold')
    a, b = [np.array([row[m]['success'] for row in rows]) for m, _, _ in policies]
    for name, expected in [('gained', ~a & b), ('lost', a & ~b), ('both', a & b), ('neither', ~a & ~b)]:
        if change[name] != expected.sum():
            raise ValueError('Inconsistent layout pairing')
    _label(fig, LEFT, .535, f'{after} only   {change["gained"]}       {before} only   {change["lost"]}       '
           f'Both   {change["both"]}       Neither   {change["neither"]}', 12, SOFT)
    delta = change['success']
    lo, hi = np.multiply(delta['ci95'], 100.)
    _label(fig, LEFT, .490, f'Change   {100*delta["improvement"]:+.1f} pp', 12.5, bold=True)
    _label(fig, EDGE, .490, f'Paired 95% interval   [{lo:+.1f}, {hi:+.1f}] pp', 11.6, SOFT, align='right')


def _undershoot(fig, rows, primary):
    _label(fig, MID, .758, 'B    Error along the goal line (mm)', 15.8, bold=True)
    _label(fig, RIGHT, .758, 'Sorted by policy', 11.2, SOFT, align='right')
    ax = _axes(fig, [.588, .560, .368, .15])
    ax.axhspan(-10., 10., color='#e2ecdf')
    ax.axhline(0., color=SOFT, lw=1.2)
    ax.axhline(-10., ls='--', color=RUST, lw=1.3)
    for j, (m, name, color) in enumerate(POLICIES):
        values = np.sort([r[m]['longitudinal_mm'] for r in rows])
        count = int((values < -10.).sum())
        if not np.isfinite(values).all() or count != primary[m]['short_over_10_mm']:
            raise ValueError('Inconsistent undershoot count')
        ax.plot(np.linspace(0, 1, len(rows)), values, color=color, lw=2.4)
        _label(fig, MID+.100*j, .490, f'{name}   {count}/{len(rows)}', 11.6, color, True)
    ax.set(xlim=(0., 1.), xticks=np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    _label(fig, RIGHT, .490, 'more than 10 mm short', 11.6, SOFT, align='right')


def _controls(fig, ablate, ablations=ABLATIONS):
    _label(fig, LEFT, .398, 'C    Ablations', 16, bold=True)
    _label(fig, EDGE, .398, f'{ablate["layouts"]} separate matched layouts', 11.6, SOFT, align='right')
    columns = [.252, .331, .403, .488]
    for x, name in zip(columns, ('Hits', 'Breaches', 'Passes', 'P95 ms')):
        _label(fig, x, .344, name, 11.3, SOFT, align='right')
    _line(fig, LEFT, .32, EDGE)
    for j, (m, name) in enumerate(ablations):
        y = .29-.046*j
        stats, full = ablate[m], m == 'full'
        if full:
            _line(fig, LEFT, y+.024, EDGE)
        style = dict(color=GREEN if full else INK, bold=full)
        _label(fig, LEFT, y, name, 12.3, **style)
        for x, value in zip(columns, [stats['within_10_mm'], stats['breaches'],
                                       stats['successes'], f'{stats["search"]["p95_ms"]:.1f}']):
            _label(fig, x, y, str(value), 12.3, align='right', **style)
    _label(fig, LEFT, .093, 'A target hit counts as a pass only if both neighbors stay within bounds.',
           11, SOFT)


def _latency(fig, rows, primary, policies=POLICIES, deadline=150):
    _label(fig, MID, .398, 'D    Search time (ms)', 16, bold=True)
    _label(fig, RIGHT, .398, f'P95 target below {deadline:g} ms', 11.6, RUST, align='right')
    ax = _axes(fig, [.588, .166, .368, .173])
    ax.axhline(.95, ls='--', lw=1., color=SOFT)
    ax.axvline(deadline, ls='--', lw=1.5, color=RUST)
    edge = deadline + 15.
    for j, (m, name, color) in enumerate(policies):
        times = np.sort([s['planning_ms'] for row in rows for s in row[m]['searches']])
        p95 = np.percentile(times, 95)
        np.testing.assert_allclose([len(times), p95],
                                   [primary[m]['search'][k] for k in ('decisions', 'p95_ms')])
        edge = max(edge, 1.03*times[-1])
        ax.step(np.r_[0., times], np.arange(len(times)+1)/len(times), where='post', lw=2.1, color=color)
        ax.scatter([p95], [.95], s=60, ec=PAPER, color=color, zorder=4)
        _label(fig, MID+.215*j, .093, f'{name}   {len(times)} calls   P95 {p95:.1f} ms', 11.4, color, True)
    ax.set(xlim=(0., edge), ylim=(0., 1.05), yticks=[0., .5, .95])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))


def render(primary, ablate, output, *, policies=POLICIES, ablations=ABLATIONS,
           target=.5, deadline=150, panel=_undershoot, title='V45–V46'):
    rows = checked(primary, [m for m, _, _ in policies])
    checked(ablate, [m for m, _ in ablations])
    if (len(rows), ablate['layouts']) != (104, 12):
        raise ValueError('Expected 104 primary layouts and 12 ablation layouts')
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, f'PHYSICAL AI SIMULATION LAB     /     {title}', 12, GREEN, True)
        _label(fig, RIGHT, .949, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback', 12, SOFT, align='right')
        _label(fig, LEFT, .885, f'Franka placement across {len(rows)} paired layouts', 26, bold=True)
        _label(fig, LEFT, .832, 'Up to five pushes. The target must finish within 10 mm of the goal. '
               'Both neighbors must stay within 20 mm of reset at every 240 Hz tick.', 12.2, SOFT)
        _line(fig, LEFT, .799, RIGHT, INK, 1.2)
        _outcomes(fig, rows, primary, policies, target)
        panel(fig, rows, primary)
        _line(fig, LEFT, .444, RIGHT)
        _controls(fig, ablate, ablations)
        _latency(fig, rows, primary, policies, deadline)
        _line(fig, LEFT, .062, RIGHT)
        _label(fig, LEFT, .032, 'Paired intervals resample layouts within friction groups.   pp = percentage points.',
               10.7, SOFT)
        _label(fig, RIGHT, .032, 'Search time excludes sensing, visual servo updates and arm motion.',
               10.7, SOFT, align='right')
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    reports = [read(args.root/f'scores/{name}.json') for name in ('paired', 'ablate')]
    render(*reports, args.root/'franka.png')
