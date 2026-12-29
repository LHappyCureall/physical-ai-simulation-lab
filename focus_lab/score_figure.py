"""Plot the checked V132 control outcomes and a synchronized pair of camera frames."""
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
    _label(fig, LEFT, .95, 'PHYSICAL AI SIMULATION LAB   /   V132', 12, GREEN, True)
    _label(fig, RIGHT, .95, right, 12, SOFT, align='right')
    _label(fig, LEFT, .883, title, 24, bold=True)
    _line(fig, LEFT, .84, RIGHT)


def rectangle(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, fc=color))


def outcomes(fig, study):
    _label(fig, LEFT, .79, 'A    Paired outcomes', 15, bold=True)
    _label(fig, RIGHT, .79, 'Final target error ≤10 mm   ·   Both neighbors within 20 mm throughout',
           11.5, SOFT, align='right')
    pairs = study['paired']['v128_vs_full']
    colors = [(LIGHT, 'Neither', 'neither'), (RUST, 'V128 only', 'lost'),
              (BLUE, 'V132 only', 'gained'), (GREEN, 'Both', 'both')]
    for j, (color, label, key) in enumerate(colors):
        x = .11 + j*.174
        rectangle(fig, x, .515, .012, .019, color)
        _label(fig, x+.019, .515, f"{label}   {pairs[key]}", 12)
    for i, split in enumerate(FAMILIES):
        y = .725-i*.052
        cohort = study['cohorts'][split]
        _label(fig, LEFT, y, split.capitalize(), 12, bold=True)
        for j, row in enumerate(c for c in study['cases'] if c['split'] == split):
            color = colors[int(row['v128']['success'])+2*int(row['full']['success'])][0]
            rectangle(fig, .11+j*.026, y, .023, .037, color)
        _label(fig, RIGHT, y, f"{cohort['v128']['successes']}   →   {cohort['full']['successes']}  /  27",
               12, bold=True, align='right')
    _label(fig, RIGHT, .515, f"{study['v128']['successes']}   →   {study['full']['successes']}  /  108",
           13, GREEN, True, 'right')
    _line(fig, LEFT, .47, RIGHT)


def ablations(fig, controls):
    _label(fig, LEFT, .426, 'B    Ablations', 15, bold=True)
    _label(fig, .466, .426, '12 shared layouts per policy', 11, SOFT, align='right')
    cols = (.298, .374, .466)
    for x, label in zip(cols, ('Pass', 'Breach', 'P95 (ms)')):
        _label(fig, x, .368, label, 11, SOFT, align='right')
    _line(fig, LEFT, .345, .466)
    names = ('One post-probe image', 'Prior search', 'Overhead view only',
             'Prior servo', 'Prior rotation model', 'Prior learned fees', 'Full V132')
    for j, (mode, name) in enumerate(zip(CONTROLS, names, strict=True)):
        q = controls[mode]
        y = .32-j*.038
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
    for x, label, color in zip(columns, ('V128', 'V132'), (RUST, BLUE)):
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
        heading(fig, 'One shared first push on each of 108 layouts', 'Franka in Isaac Sim   /   Five pushes allowed')
        outcomes(fig, study)
        ablations(fig, controls)
        latency(fig, study)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def example(root, study):
    """First descent recovering the target and all three poses, without selecting on success."""
    options = ((r, f) for r in study['cases'] for f in r['full']['preflight']
               if 0 in f['recovered'] and f['valid_poses'] == 3)
    r, f = next(options)
    s, i, t = r['split'], r['case'], f['tick']
    with np.load(root/'paired'/s/f'full-{i:03d}.npz', allow_pickle=False) as z:
        def image(camera):
            j, = np.flatnonzero(z[camera+'_ticks'] == t)
            return z[camera+'_rgb'][j]
        return f"{s.capitalize()} {i:03d}   /   Decision {f['stroke']+1}   /   Tick {t}", f, image('pre'), image('aux')


def cameras(root, study, output):
    fig = plt.figure(figsize=(15, 9.5), facecolor=PAPER)
    try:
        heading(fig, 'Recovering a missing target pose during descent', 'V132   /   108 independent layouts')
        key, f, top, side = example(root, study)
        _label(fig, LEFT, .792, 'A    Overhead and oblique views at the same instant', 15, bold=True)
        _label(fig, RIGHT, .792, key, 11.5, SOFT, align='right')
        error = f['recovered_xyz_mm'][f['recovered'].index(0)]
        for x, rgb, label in ((LEFT, top, f"Overhead   ·   {f['primary']} of 3 poses   ·   Target fit missing"),
                              (MID, side, f"Combined   ·   3 of 3 poses   ·   Target error {error:.2f} mm")):
            ax = fig.add_axes([x, .385, .43, .366])
            ax.imshow(rgb)
            ax.set_axis_off()
            _label(fig, x+.215, .351, label, 12, INK, True, 'center')
        _line(fig, LEFT, .311, RIGHT)
        _label(fig, LEFT, .27, 'B    Body poses across all frames', 15, bold=True)
        for j, (color, name) in enumerate(((GREEN, 'Overhead'), (BLUE, 'Recovered'), (LIGHT, 'Still missing'))):
            start = .53 + j*.141
            rectangle(fig, start, .27, .012, .019, color)
            _label(fig, start+.018, .27, name, 11.5)
        full = study['focus']['by_mode']['full']
        for j, (k, name) in enumerate((('preflight', 'Descent'), ('servo', 'Servo'))):
            q = full[k]
            y = .202-.062*j
            _label(fig, LEFT, y, name, 12, bold=True)
            total = q['frames']*3
            start = .132
            for n, color in ((q['top'], GREEN), (q['gained'], BLUE), (total-q['poses'], LIGHT)):
                width = .484*n/total
                rectangle(fig, start, y, width, .043, color)
                if width > .055:
                    _label(fig, start+width/2, y, f'{n:,}', 11, INK if color==LIGHT else PAPER, True, 'center')
                start += width
            _label(fig, RIGHT, y, f"{q['poses']:,} of {total:,} poses   ·   {q['gained']:,} recovered   ·   "
                   f"{q['recovered_xyz_mm']['p95']:.2f} mm P95", 11.4, align='right')
        _line(fig, LEFT, .095, RIGHT)
        _label(fig, LEFT, .052, 'P95 measures 3D position error on recovered poses only.', 10.7, SOFT)
        _label(fig, RIGHT, .052, f"Post-probe XY error P95   ·   one image {full['top_error_mm']['p95']:.3f} mm"
               f"   ·   three images {full['error_mm']['p95']:.3f} mm", 10.7, SOFT, align='right')
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def main(root):
    results = [read(root/'scores'/f'{k}.json') for k in ('paired', 'ablate')]
    for key, data in zip(('paired', 'ablate'), results):
        block_report(key, data)
    paired(*results, root/'franka.png')
    cameras(root, results[0], root/'overview.png')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    main(cli.parse_args().root)
