"""V127 recurrent and tilt forecasts under the same executed strokes."""
import numpy as np

from lateral_lab.spin_figure import INK,TEAL,BLUE,ORANGE,MUTED,style


def draw(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig = plt.figure(figsize=(15,10),facecolor='white')
    rows = result['paired']['full']['all']
    timing = result['timing']['all']
    valid = [j for j,r in enumerate(rows) if r['windows']]
    x = np.arange(len(valid))
    labels = [f"{j+1} step"+('s' if j else '')+f"\n{rows[j]['windows']} windows" for j in valid]
    fig.text(.055,.946,'How reliable are the spin forecasts?',fontsize=25,color=INK,weight='bold')
    fig.text(.055,.904,'Franka in Isaac Sim    /    RGB-D observations through the start of each forecast    /    V123 and V127 on the same commands',
             fontsize=12.5,color=MUTED)
    a,b,c = [fig.add_axes([x,.58,.251,.19]) for x in (.064,.389,.714)]
    titles = [('Orientation error','Mean SO(3) angle in degrees'),
              ('Extreme events','Errors above 30° resolved or introduced'),
              ('Large errors','Number above 30° at each horizon')]
    for ax,(title,subtitle) in zip((a,b,c),titles,strict=True):
        style(ax)
        left = ax.get_position().x0
        fig.text(left,.834,title,fontsize=15,color=INK,weight='bold')
        fig.text(left,.801,subtitle,fontsize=11,color=MUTED)
        ax.set_xticks(x,labels)
        ax.set_xlim(-.5,len(valid)-.5)
        ax.tick_params(axis='x',labelsize=9)
    for offset,key,label,color in [(-.18,'earlier','V123',MUTED),(.18,'current','V127',TEAL)]:
        a.bar(x+offset,[rows[j][key]['mean'] for j in valid],width=.32,color=color,label=label)
    for shift,key,label,color in [(-.18,'tail_removed','Resolved',TEAL),(.18,'tail_added','New',ORANGE)]:
        b.bar(x+shift,[timing[j][key] for j in valid],width=.32,color=color,label=label)
    b.yaxis.set_major_locator(MaxNLocator(integer=True))
    a.axhline(10.,ls='--',color=ORANGE,lw=1.2,label='10° target')
    c.bar(x-.18,[rows[j]['expected'] for j in valid],width=.32,color=BLUE,label='V127 expected')
    c.bar(x+.18,[rows[j]['extreme'] for j in valid],width=.32,color=ORANGE,label='Observed')
    for ax in (a,b,c):
        ax.set_ylim(0,ax.get_ylim()[1]*1.27)
        ax.legend(frameon=False,ncol=2 if ax is c else 3,loc='upper left',fontsize=9,
                  labelcolor=INK,handlelength=1.45,columnspacing=1.25)

    d,e = fig.add_axes([.064,.148,.445,.229]),fig.add_axes([.604,.148,.361,.229])
    for ax in (d,e):
        style(ax)
    fig.text(.064,.448,'Four-step errors by predicted risk',fontsize=16,color=INK,weight='bold')
    fig.text(.064,.415,'Blue bars show V127 radii. Orange dots fall outside them.',fontsize=11,color=MUTED)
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
        bins = rows[0]['comparison']['v127_bins']
        groups = [s for s in bins if s['windows']]
        xx = np.array([s['expected']/s['windows'] for s in groups])
        yy = np.array([s['events']/s['windows'] for s in groups])
        fig.text(.604,.448,'Risk of an error over 30°',fontsize=16,color=INK,weight='bold')
        fig.text(.604,.415,'One step ahead on all strokes. Labels show counts.',fontsize=11,color=MUTED)
        e.plot([0,1],[0,1],ls='--',lw=1.5,color=MUTED)
        e.scatter(xx,yy,s=76,c=TEAL,edgecolor='white',linewidths=.8,zorder=3)
        for i,row in enumerate(groups):
            e.annotate(str(row['windows']),(xx[i],yy[i]),xytext=(0,8),textcoords='offset points',
                       ha='center',fontsize=10,color=INK,weight='bold')
        xmax = max(.12,np.max(xx)*1.15)
        ymax = max(xmax,np.max(yy)*1.18)
        e.set(xlim=(-xmax*.05,xmax),ylim=(-ymax*.05,ymax))
        e.set_xlabel('Mean forecast in probability bin',color=MUTED,fontsize=10)
        e.set_ylabel('Fraction over 30°',color=MUTED,fontsize=10)
        info = rows[3]
        msg = (f"Four steps    /    {info['radius']['covered_layouts']} of {len(points)} errors fell inside the 90% radius. "
               f"{top['split'].title()} {top['case']:03d} reached {y[j]:.1f}°. V127 assigned it a {top['p']:.1%} chance of exceeding 30°.")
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
    label(.055,.852,f"{report['layouts']} complete V128 trajectories    /    Same final target pose in each trial    /    Mean SO(3) error in degrees",
          fontsize=12.5,color=MUTED)
    left,right = fig.add_axes([.062,.212,.417,.444]),fig.add_axes([.703,.212,.235,.444])
    label(.062,.758,'Forecast from a later observation',fontsize=16,color=INK,weight='bold')
    label(.062,.703,'Each line follows one trial. Teal shows the mean.',fontsize=11,color=MUTED)
    label(.548,.758,'Keep all four steps and change the model',fontsize=16,color=INK,weight='bold')
    label(.548,.703,'Blue shows alternatives on the same command sequence.',fontsize=11,color=MUTED)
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
    rows = [('V123',a['v123']['first'],MUTED),('V127',a['v123']['second'],TEAL),
            ('No mixture',a['no_mixture']['first'],BLUE),
            ('No experts',a['no_experts']['first'],BLUE),
            ('No memory',a['no_memory']['first'],BLUE),
            ('Raw masses',a['no_temperature']['first'],BLUE)]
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


def mixtures(result,output):
    """Expose the signed branches, prior-relative truth and model correction."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    timing = result['timing']
    rows = sorted(timing['four_steps'],key=lambda r:(-r['prior_deg'],r['index']))[:12]
    if not rows:
        raise ValueError('No four-step forecasts')
    fig = plt.figure(figsize=(15,8.4),facecolor='white')
    label = fig.text
    label(.05,.93,'Three possible turns after four forecast steps',fontsize=24,color=INK,weight='bold')
    label(.05,.87,'Signed yaw relative to V123, in degrees    /    Same four recorded actions, open loop    /    Larger dots mean higher predicted probability',
          fontsize=12.5,color=MUTED)
    left,right = fig.add_axes([.117,.20,.507,.53]),fig.add_axes([.71,.26,.239,.425])
    for ax in (left,right):
        style(ax)
    left.grid(axis='x',color='#d3ddeb',linewidth=.9,alpha=.7)
    y = np.arange(len(rows))
    q = np.array([r['turns_deg'] for r in rows])
    weights = np.array([r['mass'] for r in rows])
    truth = np.array([r['measured_residual_deg'] for r in rows])
    chosen = np.array([r['correction_deg'] for r in rows])
    names = [timing['rows'][r['index']] for r in rows]
    left.set_yticks(y,[f"{r['split'].title()} {r['case']:03d}" for r in names])
    left.tick_params(axis='y',labelsize=10)
    left.set_ylim(len(rows)-.5,-.5)
    for i,row in enumerate(rows):
        left.plot([min(q[i].min(),truth[i]),max(q[i].max(),truth[i])],[i,i],color='#bcc8dc',lw=1.2)
    left.axvline(0,color='#96a2b5',ls='--',lw=1.)
    legend = []
    for j,(name,color) in enumerate(zip(['Negative','Central','Positive'],[BLUE,MUTED,ORANGE])):
        left.scatter(q[:,j],y,s=22.+weights[:,j]*270.,color=color,zorder=2,edgecolors='white',lw=.7)
        legend.append(Line2D([0],[0],marker='o',color=color,ms=8,lw=0,label=name))
    left.scatter(chosen,y,marker='|',color=INK,s=295,lw=2.2,zorder=3)
    left.scatter(truth,y,marker='x',color=TEAL,s=78,lw=2.7,zorder=4)
    legend.extend([Line2D([0],[0],marker=m,color=c,ms=10,lw=0,mew=2.3,label=name)
                   for m,c,name in [('|',INK,'V127 correction'),('x',TEAL,'Measured')]])
    left.legend(handles=legend,ncol=5,frameon=False,loc='lower center',fontsize=10,
                columnspacing=.7,handletextpad=.2,bbox_to_anchor=(.5,1.015),labelcolor=INK)
    left.set_xlabel('Residual heading (degrees)',fontsize=11,color=MUTED)
    h = timing['all'][3]
    xx = np.arange(3)
    label(.71,.762,'Predicted and observed turns',fontsize=15,color=INK,weight='bold')
    label(.71,.716,f"All {h['windows']} complete four-step trajectories",fontsize=11,color=MUTED)
    for dx,key,color,name in [(-.18,'mass_expected',BLUE,'Expected'),(.18,'mass_observed',TEAL,'Observed')]:
        b = right.bar(xx+dx,h[key],width=.34,color=color,label=name)
        right.bar_label(b,fmt='%.1f' if dx<0 else '%d',color=INK,fontsize=11,padding=4)
    right.set_xticks(xx,['Below −5°','Within ±5°','Above 5°'])
    right.tick_params(axis='x',labelsize=9)
    right.set_ylim(0,max(1,right.get_ylim()[1]*1.42))
    right.legend(ncol=2,frameon=False,loc='upper center',fontsize=10,labelcolor=INK)
    label(.71,.189,f"Most probable class matched {h['mode_correct']} of {h['windows']}.",fontsize=11,color=INK)
    label(.05,.061,f"Left panel shows the {len(rows)} largest V123 orientation errors. The point forecast combines the central estimate with a bounded mixture correction.",
          fontsize=11.2,color=INK)
    fig.savefig(output,dpi=144,facecolor='white')
    plt.close(fig)
