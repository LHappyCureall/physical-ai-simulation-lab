"""Render Newton-PCG convergence and the all-frame tile overlap check."""
from pathlib import Path
from argparse import ArgumentParser
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
if __package__:
    from .pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line
else:
    from pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line


def render(root):
    def score(name):
        return json.loads((root/f'scores/{name}.json').read_text(encoding='utf8'))
    num = score('numerics')
    fix = score('repair')
    fig = plt.figure(figsize=(14.0,7.2),facecolor=PAPER)
    _label(fig,.037,.937,'How much does preconditioning help?',23,bold=True)
    _label(fig,.963,.937,'V19     /     NEWTON–KRYLOV',12,RUST,True,'right')
    _line(fig,.037,.882,.963)
    _label(fig,.037,.814,'Linear solve at the second Newton step',15,bold=True)
    _label(fig,.037,.757,f"{num['systems']} coupled systems    /    5 bodies    /    15 unknowns",11,SOFT)
    ax = _axes(fig,[.101,.251,.352,.435])
    steps = list(num['budgets'])
    x = np.array(steps,dtype=int)
    for key,name,color,marker in [('cg','CG',RUST,'o'),('pcg','Jacobi PCG',GREEN,'s')]:
        y = np.array([num['budgets'][k][key]['median'] for k in steps])
        ax.plot(x,y,marker=marker,ms=7,color=color,lw=2.2,label=name)
    ax.set_yscale('log')
    ax.set_ylim(6.e-5,1.4)
    ax.set_xticks(x)
    ax.set_xlabel('Krylov steps',fontsize=11.5,color=SOFT,labelpad=7)
    ax.set_ylabel('Median relative residual',fontsize=11.5,color=SOFT,labelpad=5)
    ax.legend(loc='lower left',frameon=False,fontsize=11.5,labelcolor=INK)
    _label(fig,.516,.814,'Overlap deeper than 5 mm',15,bold=True)
    _label(fig,.516,.757,'All predicted body pairs at 10 Hz    /    15-axis tile checks',11,SOFT)
    cols = [.516,.704,.788,.868,.961]
    for j,t in enumerate(['Test','Pairs','Before','After','Δ XYZ']):
        _label(fig,cols[j],.657,t,11.4,SOFT,True,'right' if j else 'left')
    for i,(key,name) in enumerate([('c19five','5 × 12 s'),('c19eight','8 × 36 s'),('c19check','6 × 18 s')]):
        d = fix[key]
        a,b = [d[m]['pair_overlap'] for m in ('before','after')]
        y = .566-i*.096
        _line(fig,.516,y+.047,.963)
        values = [name,f"{a['pair_samples']:,}",f"{a['overlapping_pairs']:,}",
                  f"{b['overlapping_pairs']:,}",f"{-d['gain_mm']['mean']:+.2f}"]
        for j,t in enumerate(values):
            _label(fig,cols[j],y,t,12.7,[INK,INK,RUST,GREEN,INK][j],j in (0,3),'right' if j else 'left')
    _label(fig,.516,.264,'The separate geometric pass moves only XY centers.',11.5,INK)
    _label(fig,.516,.209,'Δ XYZ is the increase in mean position error in mm.',11.5,SOFT)
    _line(fig,.037,.125,.963)
    c = num['budgets']['3']
    _label(fig,.037,.069,f"Three steps    /    {c['cg']['median']:.4f} → {c['pcg']['median']:.4f} median residual",12,GREEN,True)
    _label(fig,.963,.069,'The 6-body follow-up uses 32 additional worlds.',11.5,SOFT,False,'right')
    fig.savefig(root/'numerics.png',dpi=120)
    plt.close(fig)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    render(p.parse_args().root)
