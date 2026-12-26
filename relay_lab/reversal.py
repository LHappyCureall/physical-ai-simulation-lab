"""Plot two sampled post-peak trajectories and a cohort-level reversal count."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from bound_lab.momentum import reverse
from object_lab.observations import digest
from pose_lab.audit import read
from . import robot


INK = '#10233c'
MUTED = '#455e76'
FAINT = '#d7e0e8'
COLORS = (INK,'#bf520a','#007779')
NAMES = ('Measured','V86','V90')
DELAY = (0,25,50,100)


def trajectory(record,k):
    out = []
    for arm in (None,'v86','joint'):
        s = record[arm] if arm else record
        prefix = '' if arm else 'measured_'
        out.append([s[prefix+'peak'][k],*s[prefix+'tail'][k]])
    curves = np.array(out)
    if curves.shape!=(3,4) or not np.isfinite(curves).all():
        raise ValueError('Missing post-peak measurements')
    return curves


def choose(records):
    """Prefer long windows and repeated contacts. Never substitute another event class."""
    candidates = [[],[]]
    for r in records:
        for k in range(len(r['onsets'])):
            x = trajectory(r,k)
            actual,_,predicted = reverse(x[:,0],x[:,-1])
            if not actual and not predicted:
                continue
            _,split,case = r['layout'].split('/')
            repeats = int(np.count_nonzero(r['onsets'][:k+1]))
            rank = (-k,repeats<2,int(case),robot.FAMILIES.index(split),r['push'])
            candidates[int(not actual)].append((rank,r,k,x))
    return [min(c,key=lambda a:a[0]) if c else None for c in candidates]


def counts(records,h):
    samples = [trajectory(r,h-1) for r in records if len(r['onsets'])>=h]
    if not samples:
        raise ValueError('Cannot summarize empty horizon')
    x = np.stack(samples)
    event = reverse(x[:,:,:1],x[:,:,1:])
    return len(x),event.sum(0)


def draw_card(fig,col,entry):
    ax = fig.add_axes([.075+.477*col,.475,.398,.286])
    ax.set_facecolor('#ffffff')
    title = ('Measured reversal at 100 ms','V90 false alarm at 100 ms')[col]
    x0 = ax.get_position().x0
    fig.text(x0,.843,title,fontsize=17,color=INK,weight='bold')
    if entry is None:
        ax.set_axis_off()
        fig.text(x0,.716,'No qualifying example.',color=MUTED)
        return
    _,r,k,x = entry
    _,split,case = r['layout'].split('/')
    first = r['push']
    fig.text(x0,.804,f'{split.title()} {int(case):03d}    /    Push {first+k}    /    Forecast step {k+1}',
             fontsize=12,color=MUTED)
    ax.axhspan(-.05,.05,color='#eaf0f6',zorder=0)
    ax.axhline(0,color='#6d8399',lw=1.1,zorder=1)
    ax.grid(axis='y',color=FAINT,linewidth=.75,alpha=.7)
    for i,(color,line,point) in enumerate(zip(COLORS,('-','--','-'),('o','s','D'))):
        ax.plot(DELAY,x[i],line,marker=point,linewidth=2.3,ms=7.5,markeredgewidth=1.1,
                markeredgecolor='white',color=color,zorder=3+i)
    span = max(.16,1.19*float(np.abs(x).max()))
    ax.set_ylim(-span,span)
    ax.set_xlim(-5,105)
    ax.set_xticks(DELAY,['Peak','25 ms','50 ms','100 ms'])
    ax.locator_params(axis='y',nbins=5)
    ax.tick_params(axis='both',colors=MUTED,length=0,pad=8,labelsize=10.5)
    ax.spines[:].set_visible(False)
    values = '     '.join(f'{n}   {v:+.3f}' for n,v in zip(NAMES,x[:,-1]))
    fig.text(x0,.403,values,fontsize=11.5,color=INK,family='DejaVu Sans Mono')
    return dict(split=split,case=int(case),start=first,push=first+k,horizon=k+1,series=x.tolist())


def draw(root,dest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    record = read(root/'momentum.json')
    if record.get('rollout')!=digest(root/'rollout.json'):
        raise ValueError('Mismatched rollout and momentum records')
    if dest.exists():
        raise FileExistsError(dest)
    rows = record['records']
    n,sums = counts(rows,4)
    last = record['diagnostic'][-1]
    if n!=last['n']:
        raise ValueError('Incorrect four-step cohort size')
    for j,t in enumerate(DELAY[1:]):
        m = last['at_ms'][str(t)]
        if sums[:,j].tolist()!=[m['v86']['positive'],m['v86']['predicted'],m['joint']['predicted']]:
            raise ValueError('Cohort counts disagree with the audit')
    fig = plt.figure(figsize=(16,10),dpi=125,facecolor='#f7fafc')
    fig.text(.045,.95,'PHYSICAL AI SIMULATION LAB     /     V90 + V92     /     ISAAC SIM',
             color=COLORS[2],weight='bold',fontsize=11.5)
    fig.text(.045,.895,'When does the target spin back?',color=INK,fontsize=27,weight='bold')
    keys = [Line2D([0],[0],color=c,marker=p,lw=2.3,ls=ls) for c,p,ls in zip(
            COLORS,('o','s','D'),('-','--','-'))]
    fig.legend(keys,NAMES,loc='upper right',bbox_to_anchor=(.97,.94),frameon=False,
               ncol=3,fontsize=12,labelcolor=INK)
    selected = [draw_card(fig,i,entry) for i,entry in enumerate(choose(rows))]
    fig.text(.045,.352,'Vertical angular momentum in 10⁻³ kg·m²/s. Values below each chart are the 100 ms samples.',
             color=MUTED,fontsize=11.5)
    fig.text(.045,.282,f'Reversal counts across all {n} four-step windows',color=INK,fontsize=17,weight='bold')
    maximum = max(1,int(sums.max()))
    for j,t in enumerate(DELAY[1:]):
        x0 = .048+.315*j
        fig.text(x0,.233,f'{t} ms after peak',color=MUTED,fontsize=12,weight='bold')
        for i,(color,name) in enumerate(zip(COLORS,NAMES)):
            count = int(sums[i,j])
            y = .195-.042*i
            fig.text(x0,y,name,fontsize=11.5,va='center',color=INK)
            start = x0+.066
            for length,c in ((.172,FAINT),(.172*count/maximum,color)):
                fig.add_artist(Line2D([start,start+length],[y,y],transform=fig.transFigure,
                                     color=c,linewidth=9,solid_capstyle='butt'))
            fig.text(start+.195,y,str(count),fontsize=12,weight='bold',ha='right',va='center',color=color)
    fig.text(.045,.035,'A reversal requires opposite signs and both magnitudes above 0.05. '
             'The shaded band marks the threshold. Lines connect samples.',color=MUTED,fontsize=11)
    fig.savefig(dest)
    plt.close(fig)
    return dict(selected=selected,n=n,counts=sums.tolist())


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=robot.ROOT)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    print(draw(args.root,args.out or args.root/'reversal.png'))
