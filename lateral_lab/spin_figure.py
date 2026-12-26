"""Plot held-out angular errors, clustered interval coverage and missed extreme events."""
import numpy as np


INK = '#10233c'
TEAL = '#007575'
BLUE = '#3449b8'
ORANGE = '#b84c0b'
MUTED = '#49637b'
GRID = '#dae4ed'


def style(ax):
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.grid(axis='y',color=GRID,linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',colors=MUTED,labelsize=10,length=0,pad=7)


def draw(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(15,9.4),facecolor='white')
    fig.text(.055,.947,'Can the model anticipate large rotation errors?',fontsize=25,color=INK,weight='bold')
    fig.text(.055,.906,'V95   /   Franka in Isaac Sim     ·     One initial RGB-D pose, then the recorded commands without visual updates',
             fontsize=13,color=MUTED)
    rows = result['paired']['full']['all']
    valid = [(i,r) for i,r in enumerate(rows,1) if r['windows']]
    x = np.array([i for i,_ in valid])
    ax = fig.add_axes([.070,.554,.376,.232])
    bx = fig.add_axes([.558,.554,.384,.232])
    for a in (ax,bx):
        style(a)
        a.set_xlim(.65,4.35)
        a.set_xticks(range(1,5),[f"{k} step"+('s' if k>1 else '')+f"\n{r['windows']} windows"
                                  for k,r in enumerate(rows,1)])
    fig.text(.070,.848,'Mean orientation error',fontsize=16,weight='bold',color=INK)
    fig.text(.070,.813,'SO(3) angle in degrees. Bars show 95% layout bootstrap intervals.',fontsize=10.5,color=MUTED)
    fig.text(.558,.848,'Fraction of layouts covered',fontsize=16,weight='bold',color=INK)
    fig.text(.558,.813,'Every window at this horizon must lie inside the predicted radius.',fontsize=10.5,color=MUTED)
    for offset,key,color,label in [(-.07,'earlier',MUTED,'V90'),(.07,'current',TEAL,'V95')]:
        y = np.array([r[key]['mean'] for _,r in valid])
        bounds = np.array([r[key]['ci95'] for _,r in valid]).T
        ax.errorbar(x+offset,y,yerr=np.abs(bounds-y),marker='o',capsize=5,lw=1.8,
                    label=label,color=color,ms=6)
    ax.axhline(10.,color=ORANGE,ls='--',label='10° target')
    ax.set_ylim(0,max(15.,ax.get_ylim()[1]*1.27))
    ax.legend(frameon=False,loc='upper left',ncol=3,fontsize=10,labelcolor=INK)
    for offset,key,color,label in [(-.075,'constant',MUTED,'Fixed radius'),(.075,'radius',BLUE,'Adaptive radius')]:
        y = 100*np.array([r[key]['layout_rate'] for _,r in valid])
        bx.plot(x+offset,y,marker='o',lw=2.1,color=color,ms=6,label=label)
    bx.axhline(90.,color=ORANGE,ls='--',label='90% target')
    bx.set_ylim(0,123)
    bx.set_yticks([0,25,50,75,100],[f'{p}%' for p in (0,25,50,75,100)])
    bx.legend(frameon=False,loc='upper left',ncol=3,fontsize=10,labelcolor=INK)
    cx = fig.add_axes([.07,.154,.872,.222])
    style(cx)
    points = sorted(result['four_steps'],key=lambda r:(r['p'],r['radius'],r['index']))
    fig.text(.070,.424,'Four-step forecasts ranked by predicted risk',fontsize=16,color=INK,weight='bold')
    fig.text(.070,.389,'Each mark represents one layout. Orange dots exceed the predicted radius. A dotted line marks the 30° extreme-error threshold.',
             fontsize=10.5,color=MUTED)
    if points:
        i = np.arange(len(points))
        y = np.array([p['error'] for p in points])
        r = np.array([p['radius'] for p in points])
        cx.vlines(i,0,r,color='#c5d1fb',lw=min(22,445/len(points)))
        cx.scatter(i,r,s=45,marker='_',color=BLUE,zorder=3)
        cx.axhline(30.,lw=1.3,ls=':',color=ORANGE)
        cx.scatter(i,y,s=40,c=np.where(y>r,ORANGE,TEAL),edgecolor='white',lw=.6,zorder=4,clip_on=False)
        cx.set_xlim(-.7,len(points)-.3)
        cx.set_ylim(0,max(35.,cx.get_ylim()[1]))
        ids = np.unique(np.round(np.linspace(0,len(i)-1,min(len(i),9))).astype(int))
        cx.set_xticks(ids,[f"{points[j]['split'].title()} {points[j]['case']:03d}\n{points[j]['p']:.1%}" for j in ids])
        cx.set_ylabel('Angle (degrees)',color=MUTED,fontsize=11)
        if np.max(y)>np.max(r):
            j = int(y.argmax())
            cx.annotate(f"{y[j]:.1f}°",xy=(j,y[j]),xytext=(-7 if j>len(points)/2 else 7,0),
                        textcoords='offset points',ha='right' if j>len(points)/2 else 'left',
                        va='center',color=ORANGE,weight='bold',fontsize=10)
        handles = [Line2D([0],[0],color='#c5d1fb',lw=8,label='Predicted radius'),
                   Line2D([0],[0],marker='o',lw=0,color=TEAL,label='Inside'),
                   Line2D([0],[0],marker='o',lw=0,color=ORANGE,label='Outside')]
        fig.legend(handles=handles,bbox_to_anchor=(.952,.463),loc='upper right',frameon=False,
                   ncol=3,fontsize=10,labelcolor=INK)
        footer = (f"Below each layout is the estimated chance of exceeding 30°. "
                  f"The model expected {sum(p['p'] for p in points):.1f} such events across "
                  f"{len(points)} layouts. We observed {int((y>30.).sum())}.")
    else:
        cx.set_axis_off()
        footer = 'No trajectory completed four pushes after the probe.'
    fig.text(.07,.047,footer,color=INK,fontsize=11)
    fig.savefig(output,dpi=144,facecolor='white')
    plt.close(fig)
