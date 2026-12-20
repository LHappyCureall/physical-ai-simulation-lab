"""Show the frozen V49 comparison by layout without averaging away regressions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from pose_lab.audit import compare, read
from tools.pose_figure import GREEN, INK, PAPER, RULE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from . import score


def panel(fig,x,title,field,units,summary,rows):
    values = summary['errors'][field]
    a,b = values['v46'],values['learned']
    _label(fig,x,.673,title,16,bold=True)
    _label(fig,x,.627,f'V46   {a:.2f} {units}       After learning   {b:.2f} {units}',12.5,SOFT)
    ax = _axes(fig,[x+.069,.218,.356,.351])
    ax.grid(False)
    ax.grid(axis='x',color=RULE,lw=.9)
    ax.axhspan(5.5,11.5,color='#ecf1e9')
    labels,delta = [],[]
    for i,r in enumerate(rows):
        use = [a for a in r['actions'] if a['body'] == 0]
        labels.append(f"{r['split'].title()} {r['case']:02d}")
        if use:
            v = np.mean([a['v46'][field]-a['learned'][field] for a in use])
            col = GREEN if v >= 0 else RUST
            ax.plot([0.,v],[i,i],lw=2.,color=col)
            ax.scatter(v,i,color=col,s=42,zorder=3,edgecolors=PAPER)
            delta.append(v)
        else:
            ax.text(.5,i,'No target push',ha='center',va='center',transform=ax.get_yaxis_transform())
    extent = max(np.max(np.abs(delta))*1.14,.05)
    ax.set(yticks=range(12),yticklabels=labels,ylim=(11.5,-.5),xlim=(-extent,extent))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6,symmetric=True))
    ax.axvline(0.,color=INK,lw=1.15)
    _label(fig,x,.134,f"Mean reduction   {values['reduction']:+.2f} {units}",12.4,INK,True)
    ci = values['ci95']
    if ci is not None:
        _label(fig,x+.435,.134,f'95% interval   [{ci[0]:+.2f}, {ci[1]:+.2f}]',11.6,SOFT,align='right')


def render(root):
    report = read(root/'scores.json')
    explore,test = (report['summary'][k] for k in ('explore','test'))
    rows = [r for r in report['cases'] if r['phase'] == 'test']
    if len(rows) != 12 or not test['target_actions']:
        raise ValueError('Expected all 12 V49 test layouts and measured target contacts')
    compare(score.summarize(rows),test,'figure data')
    fig = plt.figure(figsize=(15.5,9.6),facecolor=PAPER)
    try:
        _label(fig,.042,.953,'PHYSICAL AI SIMULATION LAB     /     V49',12,GREEN,True)
        _label(fig,.956,.953,'Isaac Sim    •    Franka Panda    •    RGB-D labels',12,SOFT,align='right')
        _label(fig,.042,.882,'Can Franka learn from its own pushes?',26,bold=True)
        _label(fig,.042,.818,f"Exploration     {explore['layouts']} layouts    /    "
               f"{explore['changes']} changed decisions in {explore['choices']} opportunities",12.2,SOFT)
        _label(fig,.956,.818,f"Frozen test     {test['target_actions']} target pushes    /    "
               f"{len(rows)} unseen layouts",12.2,SOFT,align='right')
        _line(fig,.042,.778,.956,INK,1.2)
        _label(fig,.042,.734,'Each point shows the mean error reduction on one layout.',12,SOFT)
        _label(fig,.750,.734,'Left    Higher error',11.8,RUST,True,'right')
        _label(fig,.956,.734,'Right    Lower error',11.8,GREEN,True,'right')
        panel(fig,.042,'A    Planar position (mm)','xy_mm','mm',test,rows)
        panel(fig,.52,'B    3D rotation (degrees)','rotation_deg','°',test,rows)
        _line(fig,.042,.089,.956)
        _label(fig,.042,.046,'V46 chose every test command. Both models predicted the same target motion.',
               11.3,SOFT)
        _label(fig,.956,.046,'Overall means weight each push. Intervals resample layouts within friction groups.',
               11.3,SOFT,align='right')
        fig.savefig(root/'forecast.png',dpi=135,facecolor=PAPER)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    render(cli.parse_args().root)
