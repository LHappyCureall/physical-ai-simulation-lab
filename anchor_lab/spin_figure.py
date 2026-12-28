"""Show V106 onset, orientation, uncertainty and same-endpoint diagnostics."""
import numpy as np

from lateral_lab.spin_figure import INK,TEAL,BLUE,ORANGE,MUTED,GRID,style


def draw(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15,10),facecolor='white')
    rows = result['paired']['full']['all']
    timing = result['timing']['all']
    valid = [j for j,r in enumerate(rows) if r['windows']]
    x = np.arange(len(valid))
    labels = [f"{j+1} step"+('s' if j else '')+f"\n{rows[j]['windows']} windows" for j in valid]
    fig.text(.055,.946,'When does the target touch a neighbor?',fontsize=25,color=INK,weight='bold')
    fig.text(.055,.904,'Franka in Isaac Sim    /    Recorded commands from one RGB-D starting pose    /    V102 and V106 on the same trajectories',
             fontsize=12.5,color=MUTED)
    a,b,c = [fig.add_axes([x,.58,.251,.19]) for x in (.064,.389,.714)]
    titles = [('Orientation error','Mean SO(3) angle in degrees'),
              ('First new contact','Mean absolute timing error in milliseconds'),
              ('Large errors','Number above 30° at each horizon')]
    for ax,(title,subtitle) in zip((a,b,c),titles,strict=True):
        style(ax)
        left = ax.get_position().x0
        fig.text(left,.834,title,fontsize=15,color=INK,weight='bold')
        fig.text(left,.801,subtitle,fontsize=11,color=MUTED)
        ax.set_xticks(x,labels)
        ax.set_xlim(-.5,len(valid)-.5)
        ax.tick_params(axis='x',labelsize=9)
    for offset,key,label,color in [(-.18,'earlier','V102',MUTED),(.18,'current','V106',TEAL)]:
        a.bar(x+offset,[rows[j][key]['mean'] for j in valid],width=.32,color=color,label=label)
    for shift,metric,key,label,color in [(-.26,'onset_ms','first','Geometry',MUTED),
                                         (0,'constant_ms','first','65% phase',BLUE),
                                         (.26,'onset_ms','second','V106',TEAL)]:
        values = [timing[j][metric][key] if timing[j][metric] else np.nan for j in valid]
        b.bar(x+shift,values,width=.23,color=color,label=label)
    b.set_xticks(x,[f"{j+1} step"+('s' if j else '')+f"\n{timing[j]['new']} onsets" for j in valid])
    a.axhline(10.,ls='--',color=ORANGE,lw=1.2,label='10° target')
    c.bar(x-.18,[rows[j]['expected'] for j in valid],width=.32,color=BLUE,label='V106 expected')
    c.bar(x+.18,[rows[j]['extreme'] for j in valid],width=.32,color=ORANGE,label='Observed')
    for ax in (a,b,c):
        ax.set_ylim(0,ax.get_ylim()[1]*1.27)
        ax.legend(frameon=False,ncol=2 if ax is c else 3,loc='upper left',fontsize=9,
                  labelcolor=INK,handlelength=1.45,columnspacing=1.25)

    d,e = fig.add_axes([.064,.148,.445,.229]),fig.add_axes([.604,.148,.361,.229])
    for ax in (d,e):
        style(ax)
    fig.text(.064,.448,'Four-step errors by predicted risk',fontsize=16,color=INK,weight='bold')
    fig.text(.064,.415,'Blue bars show V106 radii. Orange dots fall outside them.',fontsize=11,color=MUTED)
    points = sorted(result['four_steps'],key=lambda r:(r['p'],r['index']))
    if not points:
        d.set_axis_off()
        e.set_axis_off()
        fig.text(.064,.32,'No trajectory supplied all four post-probe actions.',color=INK)
    else:
        y = np.array([r['error'] for r in points])
        rad = np.array([r['radius'] for r in points])
        z = np.arange(len(points))
        j = int(y.argmax())
        top = points[j]
        d.bar(z,rad,width=.76,color='#c6d3fe')
        d.scatter(z,y,color=np.where(y>rad,ORANGE,TEAL),edgecolor='white',s=36,zorder=3,clip_on=False)
        d.scatter(j,y[j],s=92,edgecolor=INK,lw=1.,facecolor='none',zorder=4)
        d.axhline(30.,lw=1.3,ls=':',color=ORANGE)
        d.set_xlim(-.85,len(z)-.15)
        d.set_ylabel('Angle (degrees)',color=MUTED,fontsize=11)
        d.set_ylim(0,max(35.,1.09*max(np.max(y),np.max(rad))))
        ids = np.unique(np.round(np.linspace(0,len(z)-1,min(len(z),6))).astype(int))
        d.set_xticks(ids,[f"{points[k]['split'].title()} {points[k]['case']:03d}\n{points[k]['p']:.1%}" for k in ids])
        d.tick_params(axis='x',labelsize=9)
        fig.text(.604,.448,'First contact after forward motion starts',fontsize=16,color=INK,weight='bold')
        fig.text(.604,.415,'One-step forecasts against the 240 Hz contact log',fontsize=11,color=MUTED)
        onset = [s for c in result['timing']['rows'] for s in c['steps']
                 if (s['onset_measured_ms'] or 0.)>0.]
        if onset:
            xx = np.array([s['onset_measured_ms'] for s in onset])
            yy = np.array([s['onset_pred_ms'] for s in onset])
            limit = np.ceil(max(xx.max(),yy.max())/50.)*50.
            e.plot([0,limit],[0,limit],ls='--',lw=1.5,color=MUTED)
            e.scatter(xx,yy,s=28,c=TEAL,alpha=.7,edgecolor='white',linewidths=.5,zorder=3)
            e.set(xlim=(0,limit),ylim=(0,limit))
            e.set_xlabel('Measured onset (ms)',color=MUTED,fontsize=10)
            e.set_ylabel('Forecast (ms)',color=MUTED,fontsize=10)
        info = rows[3]
        msg = (f"Four steps    /    {info['radius']['covered_layouts']} of {len(points)} errors fell inside the 90% radius. "
               f"{top['split'].title()} {top['case']:03d} reached {y[j]:.1f}°. V106 assigned it a {top['p']:.1%} chance of exceeding 30°.")
        fig.text(.064,.039,msg,color=INK,fontsize=11)
    fig.savefig(output,dpi=144,facecolor='white')
    plt.close(fig)


def refresh(result,output):
    """Pair endpoint errors across short forecasts and separate hindsight diagnostics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report = result['refresh']
    if not report['layouts']:
        raise ValueError('No four-step forecasts')
    fig = plt.figure(figsize=(15,6.9),facecolor='white')
    label = fig.text
    label(.055,.915,'What changes when Franka observes the scene again?',fontsize=24,color=INK,weight='bold')
    label(.055,.852,f"{report['layouts']} complete V108 trajectories    /    Same final target pose in each trial    /    Mean SO(3) error in degrees",
          fontsize=12.5,color=MUTED)
    left,right = fig.add_axes([.062,.212,.417,.444]),fig.add_axes([.703,.212,.235,.444])
    label(.062,.758,'Forecast from a later observation',fontsize=16,color=INK,weight='bold')
    label(.062,.703,'Each line follows one trial. Teal shows the mean.',fontsize=11,color=MUTED)
    label(.548,.758,'Keep all four steps and change the model',fontsize=16,color=INK,weight='bold')
    label(.548,.703,'Blue removes one part at a time from the frozen model.',fontsize=11,color=MUTED)
    style(left)
    values = np.array([r['forecasts_deg'] for r in report['rows']])
    x = np.arange(4)
    left.axhline(10,color=ORANGE,lw=1.2,ls='--')
    for y in values:
        left.plot(x,y,lw=1.15,marker='o',ms=3,color='#8ca2c7',alpha=.5)
    means = values.mean(0)
    left.plot(x,means,lw=3,marker='o',color=TEAL,ms=8)
    left.set_xticks(x,[f"{4-i} step"+('s' if i<3 else '')+f"\nPush {i+2} start" for i in x])
    left.set_xlim(-.24,3.24)
    left.set_ylim(0,max(20.,values.max()*1.06))
    for i,v in enumerate(means):
        left.annotate(f'{v:.2f}°',(i,v),xytext=(0,12),textcoords='offset points',ha='center',
                      fontsize=11,color=TEAL,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=1.4))
    a = result['timing']['all'][3]['alternatives']
    rows = [('V102',a['v102']['first'],MUTED),('V106',a['v102']['second'],TEAL),
            ('Constant onset',a['constant_onset']['first'],BLUE),
            ('No transfer update',a['no_transfer']['first'],BLUE),
            ('No residual carry',a['no_memory']['first'],BLUE),
            ('Fixed uncertainty',a['fixed_uncertainty']['first'],BLUE)]
    for i,(title,value,color) in enumerate(rows):
        right.barh(i,value,height=.53,color=color)
        right.text(-.5,i,title,ha='right',va='center',color=INK,fontsize=11)
        right.text(value+.32,i,f'{value:.2f}°',ha='left',va='center',color=INK,fontsize=11,weight='bold')
    right.axvline(10,color=INK,ls='--',lw=1.5)
    right.text(10.,5.85,'10° goal',va='center',ha='center',color=INK,fontsize=11)
    right.set_xlim(0,max(12.,max(v for _,v,_ in rows)*1.15))
    right.set_ylim(5.48,-.48)
    right.set_axis_off()
    label(.062,.047,'Later starts combine a shorter horizon with refreshed state and contact estimates. Only the first column tests four-step prediction.',
          fontsize=11.7,color=INK)
    fig.savefig(output,dpi=144,facecolor='white')
    plt.close(fig)
