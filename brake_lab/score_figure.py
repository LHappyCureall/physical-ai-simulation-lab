"""Plot the checked V144 outcomes, brake events and recovery decisions."""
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
    _label(fig, LEFT, .95, 'PHYSICAL AI SIMULATION LAB   /   V144', 12, GREEN, True)
    _label(fig, RIGHT, .95, right, 12, SOFT, align='right')
    _label(fig, LEFT, .883, title, 24, bold=True)
    _line(fig, LEFT, .84, RIGHT)


def rectangle(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, fc=color))


def outcomes(fig, study):
    _label(fig, LEFT, .79, 'A    Paired outcomes', 15, bold=True)
    _label(fig, RIGHT, .79, 'Final target error ≤10 mm   ·   Both neighbors within 20 mm throughout',
           11.5, SOFT, align='right')
    pairs = study['paired']['v140_vs_full']
    colors = [(LIGHT, 'Neither', 'neither'), (RUST, 'V140 only', 'lost'),
              (BLUE, 'V144 only', 'gained'), (GREEN, 'Both', 'both')]
    for j, (color, label, key) in enumerate(colors):
        x = .11 + j*.174
        rectangle(fig, x, .515, .012, .019, color)
        _label(fig, x+.019, .515, f"{label}   {pairs[key]}", 12)
    for i, split in enumerate(FAMILIES):
        y = .725-i*.052
        cohort = study['cohorts'][split]
        _label(fig, LEFT, y, split.capitalize(), 12, bold=True)
        for j, row in enumerate(c for c in study['cases'] if c['split'] == split):
            color = colors[int(row['v140']['success'])+2*int(row['full']['success'])][0]
            rectangle(fig, .11+j*.026, y, .023, .037, color)
        _label(fig, RIGHT, y, f"{cohort['v140']['successes']}   →   {cohort['full']['successes']}  /  27",
               12, bold=True, align='right')
    _label(fig, RIGHT, .515, f"{study['v140']['successes']}   →   {study['full']['successes']}  /  108",
           13, GREEN, True, 'right')
    _line(fig, LEFT, .47, RIGHT)


def ablations(fig, controls):
    _label(fig, LEFT, .426, 'B    Ablations', 15, bold=True)
    _label(fig, .466, .426, '12 shared layouts per policy', 11, SOFT, align='right')
    cols = (.298, .374, .466)
    for x, label in zip(cols, ('Pass', 'Breach', 'P95 (ms)')):
        _label(fig, x, .368, label, 11, SOFT, align='right')
    _line(fig, LEFT, .345, .466)
    names = ('Monitor without braking', 'V138 return adjustment', 'Prior rotation model',
             'No recovery surcharge', 'Full V144')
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
    for x, label, color in zip(columns, ('V140', 'V144'), (RUST, BLUE)):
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
        heading(fig, 'Franka with visual braking and recovery', 'Isaac Sim   /   Same 108 new starts')
        outcomes(fig, study)
        ablations(fig, controls)
        latency(fig, study)
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def largest(study, root):
    """Pick the issued post-probe stroke with the largest physical peak."""
    c, k, stroke = max(((c,k,s) for c in study['cases'] for k,s in enumerate(c['full']['strokes']) if k),
                       key=lambda x:x[2]['peak_mm'])
    raw = root/'paired'/c['split']/f"full-{c['case']:03d}.npz"
    with np.load(raw,allow_pickle=False) as z:
        xy = z['state'][:,1:,:2].astype(float)
    start, end = stroke['start'],stroke['end']
    drift = np.linalg.norm(xy[start:end+1]-xy[0],axis=2).max(1)*1000.
    np.testing.assert_allclose(drift.max(),stroke['peak_mm'],atol=1.e-8,rtol=0.)
    return c,k,stroke,drift


def timeline(fig, selection):
    c,k,s,drift = selection
    label = f"{c['split'].capitalize()} {c['case']:03d}   /   Push {k+1}"
    _label(fig, LEFT, .79, 'A    Largest measured drift after the probe', 15, bold=True)
    _label(fig, RIGHT, .79, label, 13, SOFT, align='right')
    begin,end,raised = s['phase_ticks']
    samples = c['full']['events'][k]
    time = np.array([e['tick'] for e in samples])
    forecast = np.array([e['forecast_mm'] for e in samples])
    trimmed = np.array([e['trim_mm'] for e in samples])
    x = np.arange(s['start'],s['end']+1) - begin
    ax = fig.add_axes([LEFT+.036, .494, .66, .246], facecolor=PAPER)
    ax.set(xlim=(-8,raised-begin+12),ylim=(0,max(25.,np.max(drift),max(forecast,default=0.))*1.18))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=LIGHT,lw=.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5,labelsize=10,colors=SOFT)
    ax.axvspan(end-begin,raised-begin,color='#e2ede7',alpha=.92)
    ax.axhline(20.,color=RUST,lw=1.,ls='--')
    ax.plot(x,drift,color=INK,lw=2.0)
    if len(samples):
        ax.scatter(time,forecast,color=BLUE,s=24,linewidth=0,zorder=5)
    ax.text(end-begin+1.,ax.get_ylim()[1]*.9,'Lift',color=GREEN,fontsize=10.5,fontweight='bold')
    trims = time[trimmed>1.e-6]
    if len(trims):
        ax.axvline(trims[0],color=RUST,lw=1.5)
    ax.set_xlabel('Physics ticks from start of push   /   240 Hz',fontsize=10.5,color=SOFT)
    ax.set_ylabel('Neighbor displacement (mm)',fontsize=10.5,color=SOFT)
    for i,(color,name) in enumerate(((INK,'Measured'),(BLUE,'Servo forecast'),(RUST,'20 mm limit (dashed)'))):
        y = .70-i*.048
        rectangle(fig,.767,y,.015,.014,color)
        _label(fig,.792,y,name,11.2)
    _label(fig,.767,.553,f"Peak   {np.max(drift):.2f} mm",11.5,bold=True)
    text = f'First trim at tick {trims[0]}' if len(trims) else 'No effective trim'
    _label(fig,.767,.507,text,11.5,RUST,True)
    _line(fig,LEFT,.402,RIGHT)


def panel(fig, x, title, rows):
    _label(fig,x,.356,title,15,bold=True)
    for i,(name,value) in enumerate(rows):
        y = .302-i*.043
        _label(fig,x,y,name,11.4)
        _label(fig,x+.424,y,str(value),11.4,BLUE,i==0,'right')
    _line(fig,x,.067,x+.424)


def overview(study, root):
    q = study['brake']['by_mode']['full']
    fig = plt.figure(figsize=(15,10.5),facecolor=PAPER)
    try:
        heading(fig,'From a visual warning to a shorter push','V144   /   108 independent layouts')
        timeline(fig,largest(study,root))
        panel(fig,LEFT,'B    Applied braking',[
            ('Strokes with an alarm',q['alarm_strokes']),
            ('Strokes with a shorter request',q['trimmed_strokes']),
            ('Layouts with a shorter request',q['trimmed_layouts']),
            ('Layouts that passed after a trim',q['trimmed_passes']),
            ('Layouts with a trim and a breach',q['trimmed_breaches']),
            ('Of these, first trim before first crossing',q['before_crossing'])])
        panel(fig,MID,'C    Next planning decision',[
            ('Recovery calls following a brake',q['active']),
            ('No acceptable command or early stop',q['no_choice']),
            ('One distinct first command',q['single_choice']),
            ('At least two distinct first commands',q['multiple_choices']),
            ('Proposals changed by the recovery fee',q['changed']),
            ('Changes over 1 mm issued to Franka',q['changed_issued'])])
        _label(fig,LEFT,.033,'A trim is a change in the requested motion at a feedback sample.',10.5,SOFT)
        _label(fig,MID,.033,'The comparison removes only the recovery fee at the same state.',10.5,SOFT)
        fig.savefig(root/'overview.png', dpi=150)
    finally:
        plt.close(fig)


def main(root):
    results = [read(root/'scores'/f'{k}.json') for k in ('paired', 'ablate')]
    for key, data in zip(('paired', 'ablate'), results):
        block_report(key, data)
    paired(*results, root/'franka.png')
    overview(results[0], root)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    main(cli.parse_args().root)
