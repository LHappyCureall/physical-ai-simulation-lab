"""Show V119 spin feedback, orientation, uncertainty and same-endpoint diagnostics."""
import numpy as np

from lateral_lab.spin_figure import INK,TEAL,BLUE,ORANGE,MUTED,GRID,style


def momentum(result,output):
    """Inspect signed one-step prediction and local dynamics around peak speed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = result['timing']
    one = t['all'][0]
    scores = one['direction']
    raw = [(c,r) for c in t['rows'] for r in c['steps']]
    if not raw:
        raise ValueError('No post-probe motion')
    timeline = np.asarray(t['offsets_ms'])
    fig = plt.figure(figsize=(15,10),facecolor='white')
    label = fig.text
    label(.055,.945,'Where does the angular momentum go?',fontsize=25,color=INK,weight='bold')
    label(.055,.902,'V119 in Isaac Sim    /    Angular momentum in mN·m·s    /    Time relative to maximum angular speed',
          fontsize=12.5,color=MUTED)
    left,right = .075,.562
    a,b,c,d = [fig.add_axes([x,y,.39,.216]) for y in (.573,.149) for x in (left,right)]
    for ax in (a,b,c,d):
        style(ax)
    label(left,.853,'Next stroke, one step ahead',fontsize=16,color=INK,weight='bold')
    label(left,.820,f"{scores['v119']} of {scores['resolved']} resolved peak directions correct",
          fontsize=11,color=MUTED)
    x = np.array([r['peak_measured'] for _,r in raw])
    y = np.array([r['peak'] for _,r in raw])
    limit = max(.2,np.ceil(max(abs(x).max(),abs(y).max())*2.)*.5)
    a.plot([-limit,limit],[-limit,limit],ls='--',lw=1.3,color=MUTED)
    a.axhline(0,lw=1.,color=MUTED)
    a.axvline(0,lw=1.,color=MUTED)
    wrong = (abs(x)>scores['threshold'])&(x*y<=0.)
    a.scatter(x,y,s=29,c=np.where(wrong,ORANGE,TEAL),edgecolor='white',linewidths=.5,alpha=.79,zorder=4)
    a.set(xlim=(-limit,limit),ylim=(-limit,limit))
    a.set_xlabel('Measured peak   /   Orange marks an incorrect sign',color=MUTED,fontsize=10)
    a.set_ylabel('Forecast peak',color=MUTED,fontsize=10)
    label(right,.853,'Error in each momentum component',fontsize=16,color=INK,weight='bold')
    label(right,.820,'One-step RMSE on valid samples. Short ticks mark a zero prediction.',fontsize=11,color=MUTED)
    curves = one['transport_3d']['curves']
    for j,color in enumerate((TEAL,BLUE,ORANGE)):
        loc = np.arange(4)+(j-1)*.23
        b.bar(loc,np.array(curves['rmse'])[:,j],width=.21,color=color,label='XYZ'[j])
        b.scatter(loc,np.array(curves['zero_rmse'])[:,j],s=170,marker='_',color=INK,zorder=4)
    b.set_ylim(0,b.get_ylim()[1]*1.24)
    b.set_xticks(np.arange(4),['Target','Neighbor 1','Neighbor 2','Orbital'])
    b.set_ylabel('RMSE',color=MUTED,fontsize=10)
    b.legend(frameon=False,ncol=3,loc='upper center',fontsize=10,labelcolor=INK)
    # Among sign reversals, compare the best- and worst-predicted endpoints.
    threshold = scores['threshold']
    reversals = [(case,r) for case,r in raw if r['peak_measured']*r['preceding_measured']<0.
                 and min(abs(r['peak_measured']),abs(r['preceding_measured']))>threshold]
    pool = reversals if len(reversals)>=2 else raw
    ordered = sorted(pool,key=lambda pair:pair[1]['error_deg'])
    chosen = [ordered[0],ordered[-1]]
    def contrast(r,key):
        a = np.asarray(r[key])
        return a[:,0,2],a[:,1:,2].sum(-1)
    magnitude = max(abs(line).max() for _,row in chosen for key in ('angular','angular_measured')
                    for line in contrast(row,key))
    bound = max(.1,magnitude*1.17)
    for (case,r),ax,x0 in zip(chosen,(c,d),(left,right),strict=True):
        name = case['split'].title()+f" {case['case']:03d}   /   Push {r['push']}"
        label(x0,.435,name,fontsize=16,color=INK,weight='bold')
        label(x0,.401,f"Previous peak {r['sensor_measured']:+.2f}   /   Final orientation error {r['error_deg']:.2f}°",
              fontsize=11,color=MUTED)
        ax.axhline(0,lw=1.,color=MUTED)
        ax.axvline(0,lw=.9,ls='--',color=GRID)
        valid = np.asarray(r['profile_valid'])
        for key,ls,caption in (('angular_measured','-','Measured'),('angular','--','Predicted')):
            v,w = contrast(r,key)
            for line,color,obj in ((v,TEAL,'target'),(w,BLUE,'rest')):
                ax.plot(timeline,np.where(valid,line,np.nan),lw=2.2,marker='o',ms=3,
                        color=color,label=f'{caption} {obj}',ls=ls)
        ax.set_ylim(-bound,1.54*bound)
        ax.set_xticks(timeline)
        ax.set_xlabel('Time from peak (ms)',color=MUTED,fontsize=10)
        ax.set_ylabel('Z component',color=MUTED,fontsize=10)
        ax.legend(frameon=False,ncol=2,loc='upper center',fontsize=9,handlelength=1.3,columnspacing=1.3,labelcolor=INK)
    if pool is reversals:
        note = (f"V119 identified {scores['true_positive']} of {scores['reversals']} measured reversals. "
                "The examples show the smallest and largest one-step orientation errors among these reversals.")
    else:
        note = 'Fewer than two resolved reversals. The examples show the smallest and largest one-step orientation errors.'
    label(.065,.038,note,fontsize=11,color=INK)
    fig.savefig(output,dpi=144,facecolor='white')
    plt.close(fig)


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
    fig.text(.055,.946,'How reliable are the spin forecasts?',fontsize=25,color=INK,weight='bold')
    fig.text(.055,.904,'Franka in Isaac Sim    /    RGB-D observations through the start of each forecast    /    V115 and V119 on the same commands',
             fontsize=12.5,color=MUTED)
    a,b,c = [fig.add_axes([x,.58,.251,.19]) for x in (.064,.389,.714)]
    titles = [('Orientation error','Mean SO(3) angle in degrees'),
              ('Peak momentum','Forecast RMSE in mN·m·s'),
              ('Large errors','Number above 30° at each horizon')]
    for ax,(title,subtitle) in zip((a,b,c),titles,strict=True):
        style(ax)
        left = ax.get_position().x0
        fig.text(left,.834,title,fontsize=15,color=INK,weight='bold')
        fig.text(left,.801,subtitle,fontsize=11,color=MUTED)
        ax.set_xticks(x,labels)
        ax.set_xlim(-.5,len(valid)-.5)
        ax.tick_params(axis='x',labelsize=9)
    for offset,key,label,color in [(-.18,'earlier','V115',MUTED),(.18,'current','V119',TEAL)]:
        a.bar(x+offset,[rows[j][key]['mean'] for j in valid],width=.32,color=color,label=label)
    for shift,key,label,color in [(-.18,'first','V115',MUTED),(.18,'second','V119',TEAL)]:
        b.bar(x+shift,[timing[j]['peak'][key] for j in valid],width=.32,color=color,label=label)
    a.axhline(10.,ls='--',color=ORANGE,lw=1.2,label='10° target')
    c.bar(x-.18,[rows[j]['expected'] for j in valid],width=.32,color=BLUE,label='V119 expected')
    c.bar(x+.18,[rows[j]['extreme'] for j in valid],width=.32,color=ORANGE,label='Observed')
    for ax in (a,b,c):
        ax.set_ylim(0,ax.get_ylim()[1]*1.27)
        ax.legend(frameon=False,ncol=2 if ax is c else 3,loc='upper left',fontsize=9,
                  labelcolor=INK,handlelength=1.45,columnspacing=1.25)

    d,e = fig.add_axes([.064,.148,.445,.229]),fig.add_axes([.604,.148,.361,.229])
    for ax in (d,e):
        style(ax)
    fig.text(.064,.448,'Four-step errors by predicted risk',fontsize=16,color=INK,weight='bold')
    fig.text(.064,.415,'Blue bars show V119 radii. Orange dots fall outside them.',fontsize=11,color=MUTED)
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
        bins = rows[0]['comparison']['v119_bins']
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
        limit = max(.12,np.max(xx)*1.18,np.max(yy)*1.18)
        e.set(xlim=(-limit*.05,limit),ylim=(-limit*.05,limit))
        e.set_xlabel('Mean forecast in probability bin',color=MUTED,fontsize=10)
        e.set_ylabel('Fraction over 30°',color=MUTED,fontsize=10)
        info = rows[3]
        msg = (f"Four steps    /    {info['radius']['covered_layouts']} of {len(points)} errors fell inside the 90% radius. "
               f"{top['split'].title()} {top['case']:03d} reached {y[j]:.1f}°. V119 assigned it a {top['p']:.1%} chance of exceeding 30°.")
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
    label(.055,.852,f"{report['layouts']} complete V120 trajectories    /    Same final target pose in each trial    /    Mean SO(3) error in degrees",
          fontsize=12.5,color=MUTED)
    left,right = fig.add_axes([.062,.212,.417,.444]),fig.add_axes([.703,.212,.235,.444])
    label(.062,.758,'Forecast from a later observation',fontsize=16,color=INK,weight='bold')
    label(.062,.703,'Each line follows one trial. Teal shows the mean.',fontsize=11,color=MUTED)
    label(.548,.758,'Keep all four steps and change the model',fontsize=16,color=INK,weight='bold')
    label(.548,.703,'Blue shows alternatives. Orange uses measured momentum.',fontsize=11,color=MUTED)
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
    rows = [('V115',a['v115']['first'],MUTED),('V119',a['v115']['second'],TEAL),
            ('Direct head',a['direct']['first'],BLUE),
            ('No integral',a['no_integral']['first'],BLUE),
            ('No history',a['no_history']['first'],BLUE),
            ('Measured spin',a['oracle_angular']['first'],ORANGE)]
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
