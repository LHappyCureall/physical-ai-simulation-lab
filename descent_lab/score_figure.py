"""Generate the V128 figures and a standalone browser from checked paired traces."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from pose_lab.audit import read
from tools.pose_figure import PAPER, INK, SOFT, RUST, GREEN, _axes, _label, _line
from .score_protocol import BASELINE, CONTROLS, FAMILIES
from .score_report import block_report
from .score_view import viewer

BLUE = '#295ca8'
LIGHT = '#dbe1dc'
LEFT, MID, RIGHT = .04, .53, .96


def heading(fig, title, right):
    _label(fig, LEFT, .95, 'PHYSICAL AI SIMULATION LAB   /   V128', 12, GREEN, True)
    _label(fig, RIGHT, .95, right, 12, SOFT, align='right')
    _label(fig, LEFT, .88, title, 24, bold=True)
    _line(fig, LEFT, .836, RIGHT)


def overview(study, controls, output):
    fig = plt.figure(figsize=(15, 9), facecolor=PAPER)
    try:
        heading(fig, 'Placing a target while protecting both neighbors', 'Franka in Isaac Sim   /   108 paired starts')
        pair = study['paired']['v124_vs_full']
        _label(fig, LEFT, .79, 'A    Each square is a new layout', 15, bold=True)
        _label(fig, RIGHT, .79, '≤10 mm final error   ·   ≤20 mm drift throughout', 12, SOFT, align='right')
        palette = [(LIGHT, 'Neither', 'neither'), (RUST, 'V124 only', 'lost'),
                   (BLUE, 'V128 only', 'gained'), (GREEN, 'Both', 'both')]
        for j, (color, name, key) in enumerate(palette):
            x = .111 + j*.173
            fig.add_artist(Rectangle((x, .493), .012, .02, transform=fig.transFigure, fc=color))
            _label(fig, x+.019, .502, f"{name}   {pair[key]}", 12)
        for i, family in enumerate(FAMILIES):
            y = .725-i*.054
            data = study['cohorts'][family]
            _label(fig, LEFT, y, family.capitalize(), 12, bold=True)
            for j, r in enumerate(c for c in study['cases'] if c['split'] == family):
                color = palette[int(r['v124']['success'])+2*int(r['full']['success'])][0]
                fig.add_artist(Rectangle((.111+j*.026, y-.019), .023, .038,
                                         transform=fig.transFigure, fc=color))
            _label(fig, RIGHT, y, f"{data['v124']['successes']}   →   {data['full']['successes']}  /  27",
                   12, bold=True, align='right')
        _label(fig, RIGHT, .502, f"{study['v124']['successes']}   →   {study['full']['successes']}  /  108",
               13, GREEN, True, 'right')
        _line(fig, LEFT, .456, RIGHT)
        _label(fig, LEFT, .412, 'B    Separate ablations', 15, bold=True)
        _label(fig, .46, .412, '12 layouts per policy', 11, SOFT, align='right')
        cols = (.268, .328, .387, .461)
        for x, title in zip(cols, ['Pass', 'Breach', 'Retreat', 'P95 ms']):
            _label(fig, x, .355, title, 11, SOFT, align='right')
        _line(fig, LEFT, .335, .462)
        names = ['No sweep veto or fee', 'No visual check', 'No new tilt cost or veto',
                 'No policy update', 'Prior spin', 'Full V128']
        for j, (key, name) in enumerate(zip(CONTROLS, names, strict=True)):
            q = controls[key]
            y = .308-j*.041
            style = dict(color=BLUE if key == 'full' else INK, bold=key == 'full')
            _label(fig, LEFT, y, name, 11.5, **style)
            values = [q['successes'], q['breaches'], q['descent']['retreats'], f"{q['all_calls']['p95_ms']:.2f}"]
            for x, value in zip(cols, values):
                _label(fig, x, y, str(value), 11.5, align='right', **style)
        _label(fig, LEFT, .048, 'Pass and breach count layouts. Retreat counts interventions.', 10.7, SOFT)
        _label(fig, MID, .412, 'C    Planning latency', 15, bold=True)
        _label(fig, RIGHT, .412, 'Primary test   /   every decision', 11, SOFT, align='right')
        ax = _axes(fig, [.581, .143, .377, .224])
        ax.axhline(.95, color=SOFT, lw=1., ls='--')
        ax.axvline(80., color=SOFT, lw=1.4, ls='--')
        for j, (m, label, color) in enumerate([('v124', 'V124', RUST), ('full', 'V128', BLUE)]):
            times = np.sort([t for c in study['cases'] for t in c[m]['planning_ms']])
            p95 = study[m]['all_calls']['p95_ms']
            np.testing.assert_allclose(p95, np.percentile(times, 95))
            ax.step(np.r_[0., times], np.arange(len(times)+1)/len(times), color=color, lw=2.2, where='post')
            ax.scatter(p95, .95, s=52, color=color, ec=PAPER, zorder=4)
            _label(fig, MID+j*.224, .048, f"{label}    {len(times)} calls    P95 {p95:.2f} ms", 11, color, True)
        ax.set(xlim=(0., max(105., ax.get_xlim()[1])), ylim=(0., 1.06), yticks=[0., .5, .95])
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.set_xlabel('Wall time per decision (ms)', color=SOFT, fontsize=11)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def inspections(study):
    frames = []
    for r in study['cases']:
        for s in r['full']['searches']:
            d = s['descent128']
            if not d:
                continue
            for check in d['checks']:
                q = d['rows'][check['index']]
                margin = min(x-y for x, y in zip(check['gap_mm'], check['limits_mm'], strict=True))
                frames.append(dict(split=r['split'], case=r['case'], push=s['stroke']+1,
                                   predicted=min(q['gap_mm']), margin=margin,
                                   visible=all(check['visible']), tick=check['tick'],
                                   retreat=check['retreat'], stale=check['stale'],
                                   retry=check['retreat'] and d['selected'] is not None,
                                   ok=r['full']['success']))
    return frames


def approach(root, study, output):
    frames = inspections(study)
    meta = study['full']['descent']
    if len(frames) != meta['preflight'] or not frames:
        raise ValueError('Incomplete approach records')
    example = max(frames, key=lambda f: (f['retry'], f['retreat'], -f['margin']))
    s, i, k = example['split'], example['case'], example['push']
    case = next(r['full'] for r in study['cases'] if r['split'] == s and r['case'] == i)
    aborted = k > len(case['strokes'])
    step = case['abort'] if aborted else case['strokes'][k-1]
    lo, hi = step['start'], step['end']
    with np.load(root/'paired'/s/f'full-{i:03d}.npz', allow_pickle=False) as z:
        height = 1000.*z['tcp'][lo:hi+1, 2]
        phase = z['phase'][lo:hi]
    fig = plt.figure(figsize=(15, 8.5), facecolor=PAPER)
    try:
        heading(fig, 'What changed during descent?', f"V128   /   {len(frames)} pre-contact camera checks")
        _label(fig, LEFT, .77, 'A    Clearance before and during the approach', 15, bold=True)
        _label(fig, LEFT, .712, 'Each dot is an image paired with an encoder reading.', 11.4, SOFT)
        ax = _axes(fig, [.091, .247, .36, .387])
        ax.axhline(0., color=RUST, ls='--', lw=1.2)
        for visible, color, marker, name in ((True, GREEN, 'o', 'All poses visible'),
                                             (False, BLUE, '^', 'One or more missing')):
            group = [f for f in frames if f['visible'] == visible]
            ax.scatter([f['predicted'] for f in group], [f['margin'] for f in group],
                       s=36, alpha=.68, color=color, marker=marker, label=f'{name} ({len(group)})')
        withdrawn = [f for f in frames if f['retreat']]
        if withdrawn:
            ax.scatter([f['predicted'] for f in withdrawn], [f['margin'] for f in withdrawn],
                       ec=RUST, facecolors='none', s=105, lw=1.6, label='Retreat')
        ax.legend(loc='upper left', frameon=True, framealpha=.95, edgecolor='none', facecolor=PAPER, fontsize=10)
        ax.set_xlabel('Initial minimum gap (mm)', color=SOFT, fontsize=11)
        ax.set_ylabel('Updated clearance surplus (mm)', color=SOFT, fontsize=11)
        _label(fig, LEFT, .114, 'Clearance uses a 2 mm margin for visible bodies and 4 mm for missing poses.', 10.7, SOFT)
        _label(fig, LEFT, .071, 'A negative surplus or a measured shift over 4 mm triggers a retreat.', 10.7, SOFT)
        _label(fig, MID, .77, 'B    Measured vertical motion', 15, bold=True)
        _label(fig, RIGHT, .77, f'{s.capitalize()} {i:03d}    /    Decision {k}', 11.5, SOFT, align='right')
        reason = ('Replanned after withdrawal' if example['retry'] else
                  'Withdrew and stopped' if aborted else 'Smallest measured clearance surplus')
        _label(fig, MID, .712, reason+'   ·   '+('Layout passed' if example['ok'] else 'Layout failed'), 11.4, SOFT)
        ax = _axes(fig, [.592, .247, .361, .387])
        t = np.arange(len(height))/240.
        ax.fill_between(t, 0., 1., where=np.r_[phase == 1, False], transform=ax.get_xaxis_transform(),
                        step='post', color=LIGHT)
        ax.plot(t, height, lw=2., color=INK)
        for f in case['preflight']:
            if f['stroke'] != k-1:
                continue
            j = f['tick']-lo
            c = RUST if f['retreat'] else GREEN
            ax.scatter(t[j], height[j], s=74, color=c, ec=PAPER, zorder=5)
            ax.annotate('Withdraw' if f['retreat'] else 'Continue', (t[j], height[j]), (9, 7),
                        textcoords='offset points', color=c, fontsize=11, weight='bold')
        ax.set(xlim=(0., t[-1]), xlabel='Time from decision (s)', ylabel='Paddle height (mm)')
        _label(fig, MID, .114, 'Shading marks descent. The 240 Hz trace includes unexecuted approaches.', 10.7, SOFT)
        _label(fig, MID, .071, f"{meta['retreats']} retreats   ·   {meta['replanned']} replacement pushes   ·   "
               f"{meta['aborted']} withdrawals ending the trial", 10.7, SOFT)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def main(root):
    study, controls = [read(root/'scores'/f'{k}.json') for k in ('paired', 'ablate')]
    block_report('paired', study)
    block_report('ablate', controls)
    overview(study, controls, root/'franka.png')
    approach(root, study, root/'descent.png')
    viewer(root, study)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    main(cli.parse_args().root)
