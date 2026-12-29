"""Plot the checked V136 outcomes, action selection and measured terminal errors."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import numpy as np

from pose_lab.audit import read
from tools.pose_figure import PAPER, INK, SOFT, RUST, GREEN, _label, _line
from .score_protocol import BASELINE, CONTROLS, FAMILIES, fine_length
from .score_report import block_report

BLUE, LIGHT = '#285ca4', '#dbe1dc'
LEFT, MID, RIGHT = .04, .53, .96


def heading(fig, title, right):
    _label(fig, LEFT, .95, 'PHYSICAL AI SIMULATION LAB   /   V136', 12, GREEN, True)
    _label(fig, RIGHT, .95, right, 12, SOFT, align='right')
    _label(fig, LEFT, .883, title, 24, bold=True)
    _line(fig, LEFT, .84, RIGHT)


def rectangle(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, fc=color))


def outcomes(fig, study):
    _label(fig, LEFT, .79, 'A    Paired outcomes', 15, bold=True)
    _label(fig, RIGHT, .79, 'Final target error ≤10 mm   ·   Both neighbors within 20 mm throughout',
           11.5, SOFT, align='right')
    pairs = study['paired']['v132_vs_full']
    colors = [(LIGHT, 'Neither', 'neither'), (RUST, 'V132 only', 'lost'),
              (BLUE, 'V136 only', 'gained'), (GREEN, 'Both', 'both')]
    for j, (color, label, key) in enumerate(colors):
        x = .11 + j*.174
        rectangle(fig, x, .515, .012, .019, color)
        _label(fig, x+.019, .515, f"{label}   {pairs[key]}", 12)
    for i, split in enumerate(FAMILIES):
        y = .725-i*.052
        cohort = study['cohorts'][split]
        _label(fig, LEFT, y, split.capitalize(), 12, bold=True)
        for j, row in enumerate(c for c in study['cases'] if c['split'] == split):
            color = colors[int(row['v132']['success'])+2*int(row['full']['success'])][0]
            rectangle(fig, .11+j*.026, y, .023, .037, color)
        _label(fig, RIGHT, y, f"{cohort['v132']['successes']}   →   {cohort['full']['successes']}  /  27",
               12, bold=True, align='right')
    _label(fig, RIGHT, .515, f"{study['v132']['successes']}   →   {study['full']['successes']}  /  108",
           13, GREEN, True, 'right')
    _line(fig, LEFT, .47, RIGHT)


def ablations(fig, controls):
    _label(fig, LEFT, .426, 'B    Ablations', 15, bold=True)
    _label(fig, .466, .426, '12 shared layouts per policy', 11, SOFT, align='right')
    cols = (.298, .374, .466)
    for x, label in zip(cols, ('Pass', 'Breach', 'P95 (ms)')):
        _label(fig, x, .368, label, 11, SOFT, align='right')
    _line(fig, LEFT, .345, .466)
    names = ('No new proposals', 'Prior fine steering', 'Prior rotation model',
             'Prior search budget', 'Full V136')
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
    for x, label, color in zip(columns, ('V132', 'V136'), (RUST, BLUE)):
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
        heading(fig, 'Franka after a common first push', 'Isaac Sim   /   Same 108 new starts')
        outcomes(fig, study)
        ablations(fig, controls)
        latency(fig, study)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def endpoint(fig, rows, x, version):
    """Show individual terminal errors, with an explicit count outside the zoom."""
    radius = 28.
    _label(fig, x, .79, version+'    /    Final target positions', 15, bold=True)
    values = np.array([[r['longitudinal_mm'], r['transverse_mm']] for r in rows])
    inside = (abs(values) <= radius).all(axis=1)
    passed = np.array([r['success'] for r in rows])
    breached = np.array([r['peak_mm'] > 20. for r in rows])
    ax = fig.add_axes([x+.01, .495, .411, .255], facecolor=PAPER)
    ax.set_aspect('equal')
    ax.set(xlim=(-radius,radius), ylim=(-radius,radius), xticks=[-20,0,20], yticks=[-20,0,20])
    ax.tick_params(length=0, pad=4, labelsize=10, colors=SOFT)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=LIGHT, lw=.6)
    ax.add_patch(Circle((0,0), 10., fc='#e0eee7', ec=GREEN, lw=1.))
    for mask, color, marker in [(passed,GREEN,'o'),(~passed & ~breached,BLUE,'o'),(breached,RUST,'x')]:
        a = values[inside & mask]
        ax.scatter(a[:,0], a[:,1], color=color, marker=marker, s=22, alpha=.74)
    ax.set_xlabel('Along goal line (mm)', color=SOFT, fontsize=10)
    ax.set_ylabel('Left of goal line (mm)', color=SOFT, fontsize=10)
    _label(fig, x, .428, f"{inside.sum()} endpoints shown   ·   {(~inside).sum()} outside the ±28 mm view",
           11, SOFT)


def contacts(fig, study):
    data = study['pivot']['by_mode']['full']
    _label(fig, LEFT, .305, 'C    New third-push commands', 15, bold=True)
    denom = max(data['commands'], 1)
    for j, (field, label) in enumerate((('commands','Generated'), ('verified','Material check'),
                                       ('feasible','Drift feasible'), ('safe','Approach clear'),
                                       ('issued','Executed'))):
        y = .255-j*.038
        _label(fig, LEFT, y, label, 11.5)
        rectangle(fig, .175, y, .24, .019, LIGHT)
        rectangle(fig, .175, y, .24*data[field]/denom, .019, BLUE)
        _label(fig, .46, y, str(data[field]), 11.5, bold=True, align='right')
    _line(fig, LEFT, .077, .46)
    _label(fig, LEFT, .044, f"{data['actor_queries']} searches added a proposal. "
           f"{data['issued_passes']} layouts passed after using one.", 10.6, SOFT)


def steering(fig, study):
    data = study['pivot']['by_mode']['full']
    _label(fig, MID, .305, 'D    Where steering changed', 15, bold=True)
    cols = (.704, .831, RIGHT)
    for x, name in zip(cols, ('Strokes','Adjusted','Updates')):
        _label(fig, x, .255, name, 11, SOFT, align='right')
    _line(fig, MID, .235, RIGHT)
    for i, s in enumerate(data['stages'][1:],2):
        y = .212 - (i-2)*.036
        _label(fig, MID, y, 'Push '+str(i), 11.5)
        adjusted = sum(any(f['stroke'] == i-1 and fine_length(f) > 1.e-6
                           for f in c['full']['servo']) for c in study['cases'])
        for x, count in zip(cols, (s['executed'], adjusted, s['changes'])):
            _label(fig, x, y, str(count), 11.5, BLUE if x == RIGHT else INK, x == RIGHT, 'right')
    _line(fig, MID, .077, RIGHT)
    _label(fig, MID, .044, 'Adjusted strokes and updates count changes from V132 at the same pose.',
           10.6, SOFT)


def overview(study, output):
    fig = plt.figure(figsize=(15, 10.5), facecolor=PAPER)
    try:
        heading(fig, 'Lateral control and third-push choices', 'V136   /   108 independent layouts')
        for mode, x, name in zip(BASELINE, (LEFT,MID), ('A    V132','B    V136')):
            endpoint(fig, [c[mode] for c in study['cases']], x, name)
        for x, color, label in ((LEFT,GREEN,'Pass'),(.177,BLUE,'Outside goal'),(.346,RUST,'×   Drift breach')):
            rectangle(fig, x, .381, .012, .015, color)
            _label(fig, x+.02, .381, label, 11.5)
        _label(fig, RIGHT, .381, 'The circle marks the 10 mm goal tolerance.', 11.5, SOFT, align='right')
        _line(fig, LEFT, .346, RIGHT)
        contacts(fig, study)
        steering(fig, study)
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
