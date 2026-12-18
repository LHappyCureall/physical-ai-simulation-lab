"""Plot numerical convergence, eight-body open loop and five-body feedback separately."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pose_figure import INK, GREEN, PAPER, PURPLE, RUST, SOFT, _axes, _label, _line


def draw(root):
    def read(name):
        return json.loads((root/f'scores/{name}.json').read_text(encoding='utf8'))
    num = read('numerics')
    model = read('s21eight')['methods']
    engine = read('engine')['s21eight']
    camera = read('vision')['methods']
    budget = read('budget')['methods']
    fig = plt.figure(figsize=(15, 8.3), facecolor=PAPER)
    text = lambda *args, **kw: _label(fig, *args, **kw)
    text(.035,.938,'How much rotation drift survives a tighter contact solve?',22,INK,True)
    text(.966,.938,'V21   /   V22',12,RUST,True,'right')
    _line(fig,.035,.887,.965)
    text(.035,.835,'Contact residual   ·   N s',15,INK,True)
    text(.035,.79,f"{num['frames']} measured states, common scaling",11,SOFT)
    ax = _axes(fig,[.08,.453,.298,.285])
    ticks = ['0','1','2','4','8','16','32']
    y = [num['methods'][k]['common_residual_Ns']['mean'] for k in ticks]
    ax.semilogy(ticks,y,'o-',color=GREEN,lw=2.5,ms=6)
    ax.set_ylim(1.e-7,.15)
    ax.set_yticks([1.e-1,1.e-3,1.e-5,1.e-7])
    ax.plot([2],[y[2]],'o',color=RUST,ms=10)
    ax.annotate('Deployed', (2,y[2]), (2.6,.019),color=RUST,fontsize=11,weight='bold')
    ax.set_xlabel('Newton iterations  ·  3 CG steps each',color=SOFT,labelpad=9,fontsize=11)
    text(.446,.835,'Open-loop rotation error   ·   degrees',15,INK,True)
    text(.446,.79,'20 worlds with eight objects, averaged over each six-second interval',11,SOFT)
    ax = _axes(fig,[.476,.453,.482,.285])
    times = np.arange(6,49,6)
    for row,label,col,mark,style in [(model['v19'],'V19',RUST,'s','--'),
                                     (model['full'],'V21',GREEN,'o','-'),
                                     (engine,'PhysX with estimated properties',PURPLE,'^','-')]:
        ax.plot(times,row['six_second_deg'],label=label,marker=mark,ls=style,
                markersize=6,linewidth=2.1,color=col,mfc=PAPER if style=='--' else col)
    ax.set_xticks(times)
    ax.set_ylim(15,110)
    ax.set_yticks([20,40,60,80,100])
    ax.set_xlabel('End of interval  ·  seconds',color=SOFT,labelpad=9,fontsize=11)
    ax.legend(loc='lower center',frameon=False,ncol=3,fontsize=10.6,labelcolor=INK,
              columnspacing=1.5,handletextpad=.55)
    a,b = (budget[k]['angle_deg']['mean'] for k in ('2','8'))
    text(.035,.328,f'With the same weights, two Newton iterations gave {a:.2f}° mean error over 48 s. Eight iterations gave {b:.2f}°.',12,INK,True)
    _line(fig,.035,.283,.965)
    text(.035,.224,'After the second collision',15,INK,True)
    text(.035,.166,'8 five-body worlds  /  18 s',11,SOFT)
    text(.035,.112,'Mean over the next second',11,SOFT)
    for x,key,label in [(.32,'open','Open loop'),(.495,'feedback_1hz','1 Hz RGB-D'),
                         (.66,'raw_5hz','5 Hz RGB-D'),(.816,'feedback_5hz','5 Hz + spin prior')]:
        row = camera[key]
        col = RUST if key=='open' else GREEN
        text(x,.224,label,11.4,INK,True)
        text(x,.163,f"{row['angle_deg']['repeat']:.2f}°",18,col,True)
        text(x,.107,f"{row['xyz_mm']['repeat']:.2f} mm",11,SOFT)
    _line(fig,.035,.056,.965)
    fig.savefig(root/'dynamics.png',dpi=130)
    plt.close(fig)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    draw(cli.parse_args().root)
