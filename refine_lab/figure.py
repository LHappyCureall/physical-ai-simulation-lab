"""Matched V42 task outcomes, lateral error, ablations and planning time."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from tools.pose_figure import GREEN, INK, PAPER, RULE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

LEFT, EDGE, MID, RIGHT = .037, .495, .542, .964
BLUE = '#2d68a4'
COLORS = {'v38': BLUE, 'full': GREEN}
GROUPS = (('Both passed', 'both', 'o', GREEN), ('Only V42', 'gained', '^', '#754db2'),
          ('Only V38', 'lost', 'v', RUST), ('Both failed', 'neither', 'X', '#84908d'))
ABLATIONS = (('uniform', 'Uniform replay'), ('blind', 'No visual servo'),
             ('coarse', 'No extra finish search'), ('full', 'V42 Full'))


def checked(study, modes):
    """Recover every trial label directly from both physical tolerances."""
    rows = sorted(study['cases'], key=lambda r: (r['split'] == 'high', r['case']))
    if [(r['split'], r['case']) for r in rows] != [(s, i) for s in ('low', 'high')
                                                     for i in range(study['layouts']//2)]:
        raise ValueError('Expected one complete low and high cohort')
    for m in modes:
        policy = [row[m] for row in rows]
        miss, peak, lateral = np.array([[r['final_mm'], r['peak_mm'], abs(r['transverse_mm'])]
                                         for r in policy]).T
        if (not np.isfinite([miss, peak, lateral]).all() or np.any(peak < 0.) or
                np.any(lateral > miss+1.e-6)):
            raise ValueError('Invalid physical error')
        passed = (miss <= 10.) & (peak <= 20.)
        np.testing.assert_array_equal(passed, [r['success'] for r in policy])
        np.testing.assert_array_equal([len(rows), passed.sum(), (miss <= 10.).sum(), (peak > 20.).sum()],
                                      [study[m][k] for k in ('trials', 'successes', 'within_10_mm', 'breaches')])
    return rows


def _paired(fig, rows, primary):
    _label(fig, LEFT, .757, 'A    Joint success', 16.5, bold=True)
    n = len(rows)
    _label(fig, EDGE, .757, f'V38   {primary["v38"]["successes"]}/{n}      V42   '
           f'{primary["full"]["successes"]}/{n}', 12.5, GREEN, True, 'right')
    change = primary['paired']['v38_vs_full']
    ax = fig.add_axes([.133, .576, .363, .144])
    ax.axis('off')
    columns = n//4
    ax.set_xlim(-.55, columns-.45)
    ax.set_ylim(4.12, -.60)
    ax.axhline(1.75, color=RULE, lw=1.)
    for j, text in enumerate(('Low friction', 'High friction')):
        ax.text(-1., j*2.5+.5, text, ha='right', va='center', color=SOFT, fontsize=11.5)
    for j, (name, key, marker, color) in enumerate(GROUPS):
        a, b = ((True, True), (False, True), (True, False), (False, False))[j]
        ids = np.array([i for i, row in enumerate(rows)
                        if row['v38']['success'] == a and row['full']['success'] == b], dtype=int)
        if len(ids) != change[key]:
            raise ValueError('Matched counts differ from the comparison')
        ax.scatter(ids % columns, ids//columns+(ids >= n//2)*.5, s=75, marker=marker,
                   color=color, linewidth=0.)
        x, y = LEFT+.115*j, .545
        ax.scatter(x+.005, y, color=color, marker=marker, transform=fig.transFigure,
                   s=70, linewidth=0., clip_on=False)
        _label(fig, x+.016, y, f'{name}  {len(ids)}', 10.8, INK)
    delta = change['success']
    low, high = np.multiply(delta['ci95'], 100.)
    _label(fig, LEFT, .499, f'Pass rate change   {100*delta["improvement"]:+.1f} pp', 12.6, bold=True)
    _label(fig, EDGE, .499, f'Paired 95% interval   [{low:+.1f}, {high:+.1f}] pp', 11.6, SOFT, align='right')


def _lateral(fig, rows, primary):
    _label(fig, MID, .757, 'B    Final lateral error (mm)', 16.5, bold=True)
    _label(fig, RIGHT, .757, 'Fraction at or below each error', 11.4, SOFT, align='right')
    ax = _axes(fig, [.593, .559, .362, .15])
    xmax = 25.
    ax.axvline(10., color=RUST, lw=1.5, ls=(0, (3, 3)))
    for pos, (m, name) in enumerate((('v38', 'V38'), ('full', 'V42'))):
        v = np.sort([abs(r[m]['transverse_mm']) for r in rows])
        xmax = max(xmax, v[-1]*1.02)
        within = int((v <= 10.).sum())
        if within != len(rows)-primary[m]['transverse_over_10_mm']:
            raise ValueError('Lateral counts differ from measured errors')
        ax.step(np.r_[0., v], np.arange(len(v)+1)/len(v), color=COLORS[m], where='post', lw=2.3)
        ax.scatter([10.], [within/len(rows)], s=44, color=COLORS[m], ec=PAPER, zorder=4)
        _label(fig, MID+.099*pos, .482, f'{name}   {within}/{len(v)}', 12, COLORS[m], True)
    ax.set_ylim(0., 1.02)
    ax.set_xlim(0., xmax)
    ax.set_yticks([0., .5, 1.])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    _label(fig, RIGHT, .482, 'within 10 mm of the goal line', 11.5, SOFT, align='right')


def _controls(fig, ablate):
    n = ablate['layouts']
    _label(fig, LEFT, .396, 'C    Ablations', 16.5, bold=True)
    _label(fig, EDGE, .396, f'{n} separate matched layouts', 11.5, SOFT, align='right')
    columns = [.264, .333, .407, .487]
    for x, name in zip(columns, ('Hit', 'Breach', 'Pass', 'P95 ms')):
        _label(fig, x, .342, name, 11.5, SOFT, align='right')
    _line(fig, LEFT, .321, EDGE)
    for j, (m, name) in enumerate(ABLATIONS):
        y = .291-.046*j
        stats = ablate[m]
        full = m == 'full'
        if full:
            _line(fig, LEFT, y+.024, EDGE)
        style = dict(color=GREEN if full else INK, bold=full)
        _label(fig, LEFT, y, name, 12.4, **style)
        for x, value in zip(columns, [stats['within_10_mm'], stats['breaches'],
                                       stats['successes'], f'{stats["search"]["p95_ms"]:.1f}']):
            _label(fig, x, y, str(value), 12.4, align='right', **style)
    _label(fig, LEFT, .091, 'A hit can also breach the displacement limit. Only safe hits pass.', 11.1, SOFT)


def _timing(fig, rows, primary):
    _label(fig, MID, .396, 'D    Planning time (ms)', 16.5, bold=True)
    _label(fig, RIGHT, .396, 'P95 target below 150 ms', 11.6, RUST, align='right')
    t = {m: np.array([s['planning_ms'] for r in rows for s in r[m]['searches']]) for m in COLORS}
    bins = np.arange(0., max(180., max(x.max() for x in t.values())+20.), 10.)
    ax = _axes(fig, [.593, .165, .362, .175])
    for j, (m, name) in enumerate((('v38', 'V38'), ('full', 'V42'))):
        values = t[m]
        p95 = np.percentile(values, 95)
        np.testing.assert_allclose([len(values), p95],
                                   [primary[m]['search'][k] for k in ('decisions', 'p95_ms')])
        hist = np.histogram(values, bins)[0]/len(values)
        ax.bar(bins[:-1]+2.8+4.4*j, hist, width=4.1, color=COLORS[m])
        _label(fig, MID+.215*j, .091, f'{name}    {len(values)} searches    P95 {p95:.1f} ms',
               11.4, COLORS[m], True)
    ax.set_xlim(0., bins[-1])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.axvline(150., color=RUST, lw=1.6, ls=(0, (3, 3)))


def render(primary, ablate, output):
    rows = checked(primary, COLORS)
    if len(rows) % 4:
        raise ValueError('Expected two rows per friction group')
    checked(ablate, [m for m, _ in ABLATIONS])
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, 'PHYSICAL AI SIMULATION LAB     /     V41–V42', 12, GREEN, True)
        _label(fig, RIGHT, .949, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback', 12, SOFT, align='right')
        _label(fig, LEFT, .882, f'Franka placement across {len(rows)} paired layouts', 26, bold=True)
        _label(fig, LEFT, .833, 'Up to five pushes. The target must finish within 10 mm and both neighbors must '
               'stay within 20 mm of reset at every 240 Hz tick.', 12.4, SOFT)
        _line(fig, LEFT, .799, RIGHT, INK, 1.2)
        _paired(fig, rows, primary)
        _lateral(fig, rows, primary)
        _line(fig, LEFT, .442, RIGHT)
        _controls(fig, ablate)
        _timing(fig, rows, primary)
        _line(fig, LEFT, .062, RIGHT)
        _label(fig, LEFT, .031, 'Paired intervals resample layouts within friction group.    pp = percentage points.',
               10.7, SOFT)
        _label(fig, RIGHT, .031, 'Search timing excludes sensing, visual servo updates and arm motion.',
               10.7, SOFT, align='right')
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    reports = [json.loads((args.root/f'scores/{name}.json').read_text(encoding='utf8'))
               for name in ('paired', 'ablate')]
    render(*reports, args.root/'franka.png')
