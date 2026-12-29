"""Plot the checked V140 outcomes, candidate effects and phase-level forecasts."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from pose_lab.audit import read
from tools.pose_figure import PAPER, INK, SOFT, RUST, GREEN, _label, _line
from .score_protocol import BASELINE, CONTROLS, FAMILIES
from .score_report import block_report

BLUE, LIGHT = '#285ca4', '#dbe1dc'
LEFT, MID, RIGHT = .04, .53, .96


def heading(fig, title, right):
    _label(fig, LEFT, .95, 'PHYSICAL AI SIMULATION LAB   /   V140', 12, GREEN, True)
    _label(fig, RIGHT, .95, right, 12, SOFT, align='right')
    _label(fig, LEFT, .883, title, 24, bold=True)
    _line(fig, LEFT, .84, RIGHT)


def rectangle(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, fc=color))


def outcomes(fig, study):
    _label(fig, LEFT, .79, 'A    Paired outcomes', 15, bold=True)
    _label(fig, RIGHT, .79, 'Final target error ≤10 mm   ·   Both neighbors within 20 mm throughout',
           11.5, SOFT, align='right')
    pairs = study['paired']['v136_vs_full']
    colors = [(LIGHT, 'Neither', 'neither'), (RUST, 'V136 only', 'lost'),
              (BLUE, 'V140 only', 'gained'), (GREEN, 'Both', 'both')]
    for j, (color, label, key) in enumerate(colors):
        x = .11 + j*.174
        rectangle(fig, x, .515, .012, .019, color)
        _label(fig, x+.019, .515, f"{label}   {pairs[key]}", 12)
    for i, split in enumerate(FAMILIES):
        y = .725-i*.052
        cohort = study['cohorts'][split]
        _label(fig, LEFT, y, split.capitalize(), 12, bold=True)
        for j, row in enumerate(c for c in study['cases'] if c['split'] == split):
            color = colors[int(row['v136']['success'])+2*int(row['full']['success'])][0]
            rectangle(fig, .11+j*.026, y, .023, .037, color)
        _label(fig, RIGHT, y, f"{cohort['v136']['successes']}   →   {cohort['full']['successes']}  /  27",
               12, bold=True, align='right')
    _label(fig, RIGHT, .515, f"{study['v136']['successes']}   →   {study['full']['successes']}  /  108",
           13, GREEN, True, 'right')
    _line(fig, LEFT, .47, RIGHT)


def ablations(fig, controls):
    _label(fig, LEFT, .426, 'B    Ablations', 15, bold=True)
    _label(fig, .466, .426, '12 shared layouts per policy', 11, SOFT, align='right')
    cols = (.298, .374, .466)
    for x, label in zip(cols, ('Pass', 'Breach', 'P95 (ms)')):
        _label(fig, x, .368, label, 11, SOFT, align='right')
    _line(fig, LEFT, .345, .466)
    names = ('No direct risk fee or veto', 'No return adjustment', 'Prior rotation model',
             'Prior search budget', 'Full V140')
    for j, (mode, name) in enumerate(zip(CONTROLS, names, strict=True)):
        q = controls[mode]
        y = .313-j*.052
        style = dict(color=BLUE if mode == 'full' else INK, bold=mode == 'full')
        _label(fig, LEFT, y, name, 11.5, **style)
        for x, v in zip(cols, (q['successes'], q['breaches'], f"{q['all_calls']['p95_ms']:.2f}")):
            _label(fig, x, y, str(v), 11.5, align='right', **style)
    _label(fig, LEFT, .043, 'A breach means at least one neighbor crossed the drift limit.', 10.5, SOFT)


def latency(fig, study):
    _label(fig, MID, .426, 'C    Planning P95 by decision', 15, bold=True)
    _label(fig, RIGHT, .426, '108 pairs   /   ms', 11, SOFT, align='right')
    values = []
    for mode in BASELINE:
        times = [c[mode]['planning_ms'] for c in study['cases']]
        p95 = np.array([f['p95_ms'] for f in study['focus']['by_mode'][mode]['calls']] +
                       [study[mode]['all_calls']['p95_ms']])
        groups = [[r[k] for r in times if len(r)>k] for k in range(5)] + [sum(times, [])]
        np.testing.assert_allclose(p95, [np.percentile(g, 95) for g in groups])
        values.append(p95)
    start, width = .605, .235
    scale = width/max(85., np.max(values))
    columns = (.899, .96)
    _label(fig, MID, .368, 'Call', 11, SOFT)
    _label(fig, start+80.*scale, .368, '80 ms', 11, SOFT, align='center')
    for x, label, color in zip(columns, ('V136', 'V140'), (RUST, BLUE)):
        _label(fig, x, .368, label, 11, color, True, 'right')
    _line(fig, MID, .345, RIGHT)
    for k, name in enumerate(('Probe', 'Second', 'Third', 'Fourth', 'Fifth', 'All')):
        y = .314-k*.044
        _label(fig, MID, y, name, 11.5, bold=k in (1,5))
        for x, row, color, dy in zip(columns, values, (RUST, BLUE), (.007, -.007)):
            rectangle(fig, start, y+dy, float(row[k])*scale, .011, color)
            _label(fig, x, y, f'{row[k]:.2f}', 11.5, color, k in (1,5), 'right')
    fig.add_artist(plt.Line2D([start+80.*scale]*2, [.074, .343], color=INK, ls='--',
                              lw=1, transform=fig.transFigure))
    _label(fig, MID, .043, 'Pooled time includes stop calls and excludes sensing and travel.',
           10.5, SOFT)


def paired(study, controls, output):
    fig = plt.figure(figsize=(15, 9.5), facecolor=PAPER)
    try:
        heading(fig, 'Franka with phase-aware contact planning', 'Isaac Sim   /   Same 108 new starts')
        outcomes(fig, study)
        ablations(fig, controls)
        latency(fig, study)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def traces(study):
    """Each endpoint is paired to the issued prediction, including later servo motion."""
    for c in study['cases']:
        row = c['full']
        for s in row['searches']:
            d = s.get('descent128')
            if d and d['selected'] is not None:
                yield d['rows'][d['selected']]['phase'], row['strokes'][s['stroke']]


def forecast_scatter(fig, x, title, key, data, end):
    _label(fig, x, .793, title, 15, bold=True)
    pred = np.array([r[key+'_mm'] for r, _ in data])
    actual = np.array([s['phase_actual'][key] for _, s in data])
    ax = fig.add_axes([x+.045, .466, .33, .277], facecolor=PAPER)
    ax.set_aspect('equal')
    ax.set(xlim=(-.5, end), ylim=(-.5, end))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=SOFT, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(color=LIGHT, lw=.6)
    ax.plot([0., end], [0., end], lw=1., color=SOFT, zorder=1)
    for fn in (ax.axhline, ax.axvline):
        fn(20., color=RUST, lw=1., ls='--', zorder=1)
    for mask, color in ((actual <= 20., BLUE),(actual > 20., RUST)):
        ax.scatter(actual[mask], pred[mask], s=18, color=color, alpha=.62, linewidths=0.)
    ax.set_ylabel('Predicted peak (mm)', fontsize=10, color=SOFT)
    ax.set_xlabel('Measured peak (mm)', fontsize=10, color=SOFT)
    _label(fig, x, .394, f'Mean absolute error   {np.mean(abs(actual-pred)):.2f} mm', 11.5, INK, True)
    _label(fig, x+.425, .394, f'{sum(actual>20.)} peaks over 20 mm', 11.5, SOFT, align='right')


def trajectory(fig, q):
    _label(fig, LEFT, .305, 'C    Position error over a push', 15, bold=True)
    _label(fig, LEFT, .256, 'Mean XY error (mm)', 11.5, SOFT)
    cols = (.333, .463)
    for x, name in zip(cols, ('Target', 'Neighbors')):
        _label(fig, x, .256, name, 11.5, SOFT, align='right')
    _line(fig, LEFT, .235, .463)
    for i, label in enumerate(('First third', 'Second third', 'End of push', 'End of lift', 'Settled')):
        y = .211 - i*.034
        _label(fig, LEFT, y, label, 11.5)
        for x, k in zip(cols, ('target_xy_mm', 'neighbor_xy_mm')):
            _label(fig, x, y, f'{q[k][i]:.2f}', 11.5, BLUE if i == 4 else INK, i==4, 'right')
    _label(fig, LEFT, .025, 'Errors include registration and feedback during execution.', 10.6, SOFT)


def ablated_proposals(fig, q):
    _label(fig, MID, .305, 'D    What changed the proposed contact?', 15, bold=True)
    cols = (.854, RIGHT)
    for x, name in zip(cols, ('Risk', 'Return')):
        _label(fig, x, .256, name, 11.5, SOFT, align='right')
    _label(fig, MID, .256, 'Remove one term per search', 11.5, SOFT)
    _line(fig, MID, .235, RIGHT)
    for i, (label, field) in enumerate((('Different queue or stop', 'changes'), ('Different first contact or stop', 'contacts'))):
        y = .21 - i*.037
        _label(fig, MID, y, label, 11.5)
        for x, k in zip(cols, ('risk_', 'rl_')):
            _label(fig, x, y, str(q[k+field]), 11.5, BLUE if i else INK, i==1, 'right')
    _line(fig, MID, .146, RIGHT)
    _label(fig, MID, .116, f"{q['candidates']:,} candidates reviewed across {q['reviews']} searches.", 11.5)
    _label(fig, MID, .078, f"{q['vetoes']} candidates met the direct risk veto threshold.", 11.5)
    _label(fig, MID, .025, 'The candidate set stays fixed. Physical ablations replan.', 10.6, SOFT)


def overview(study, output):
    data = list(traces(study))
    q = study['phase']['by_mode']['full']
    if len(data) != q['selected'] or not data:
        raise ValueError('Missing phase forecasts')
    fig = plt.figure(figsize=(15, 10.5), facecolor=PAPER)
    try:
        heading(fig, 'Neighbor motion during push and lift', f"V140   /   {len(data)} issued actions after the probe")
        limit = max(max(p[k+'_mm'], s['phase_actual'][k]) for p,s in data for k in ('push', 'lift'))
        end = 5.*np.ceil(max(25.,limit)/5.)
        forecast_scatter(fig, LEFT, 'A    Push', 'push', data, end)
        forecast_scatter(fig, MID, 'B    Lift', 'lift', data, end)
        _label(fig, RIGHT, .793, 'Dashed lines mark 20 mm.', 11.5, SOFT, align='right')
        _line(fig, LEFT, .35, RIGHT)
        trajectory(fig, q)
        ablated_proposals(fig, q)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def main(root):
    results = [read(root/'scores'/f'{k}.json') for k in ('paired', 'ablate')]
    for key, data in zip(('paired', 'ablate'), results):
        block_report(key, data)
    paired(*results, root/'franka.png')
    overview(results[0], root/'overview.png')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    main(cli.parse_args().root)
