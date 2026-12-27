"""Plot measured angular profiles, open-loop accuracy and rare-event calibration."""
import numpy as np

from lateral_lab.spin_figure import INK,TEAL,BLUE,ORANGE,MUTED,GRID,style


def draw(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15,10),facecolor='white')
    rows = result['paired']['full']['all']
    impulse = result['momentum']['all']
    valid = [j for j,r in enumerate(rows) if r['windows']]
    x = np.arange(len(valid))
    labels = [f"{j+1} step"+('s' if j else '')+f"\n{rows[j]['windows']} windows" for j in valid]
    fig.text(.055,.946,'Can we predict which way the object will turn?',fontsize=25,color=INK,weight='bold')
    fig.text(.055,.904,'Franka in Isaac Sim    /    Recorded commands from one RGB-D starting pose    /    V98 and V102 on the same trajectories',
             fontsize=12.5,color=MUTED)
    a,b,c = [fig.add_axes([x,.58,.251,.19]) for x in (.064,.389,.714)]
    titles = [('Orientation error','Mean SO(3) angle in degrees'),
              ('Wrong direction','Incorrect peak signs above the noise floor'),
              ('Large errors','Number above 30° at each horizon')]
    for ax,(title,subtitle) in zip((a,b,c),titles,strict=True):
        style(ax)
        left = ax.get_position().x0
        fig.text(left,.834,title,fontsize=15,color=INK,weight='bold')
        fig.text(left,.801,subtitle,fontsize=11,color=MUTED)
        ax.set_xticks(x,labels)
        ax.set_xlim(-.5,len(valid)-.5)
        ax.tick_params(axis='x',labelsize=9)
    for offset,key,field,label,color in [(-.18,'earlier','wrong_v98','V98',MUTED),(.18,'current','wrong_v102','V102',TEAL)]:
        a.bar(x+offset,[rows[j][key]['mean'] for j in valid],width=.32,color=color,label=label)
        b.bar(x+offset,[impulse[j][field] for j in valid],width=.32,color=color,label=label)
    b.set_xticks(x,[f"{j+1} step"+('s' if j else '')+f"\n{impulse[j]['resolved']} resolved" for j in valid])
    a.axhline(10.,ls='--',color=ORANGE,lw=1.2,label='10° target')
    c.bar(x-.18,[rows[j]['expected'] for j in valid],width=.32,color=BLUE,label='V102 expected')
    c.bar(x+.18,[rows[j]['extreme'] for j in valid],width=.32,color=ORANGE,label='Observed')
    for ax in (a,b,c):
        ax.set_ylim(0,ax.get_ylim()[1]*1.27)
        ax.legend(frameon=False,ncol=3 if ax is a else 2,loc='upper left',fontsize=9,
                  labelcolor=INK,handlelength=1.45,columnspacing=1.25)

    d,e = fig.add_axes([.064,.148,.445,.229]),fig.add_axes([.604,.148,.361,.229])
    for ax in (d,e):
        style(ax)
    fig.text(.064,.448,'Four-step errors by predicted risk',fontsize=16,color=INK,weight='bold')
    fig.text(.064,.415,'Blue bars show V102 radii. Orange dots fall outside them.',fontsize=11,color=MUTED)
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
        worst = next(r for r in result['momentum']['four_steps'] if r['index']==top['index'])
        np.testing.assert_allclose(top['error'],worst['errors']['v102'],atol=1.e-5,rtol=0.)
        name = f"{top['split'].title()} {top['case']:03d}"
        fig.text(.604,.448,f"Largest final error    /    {name}",fontsize=16,color=INK,weight='bold')
        fig.text(.604,.415,f"Final push    /    {worst['positive_prob']:.1%} probability of positive spin",fontsize=11,color=MUTED)
        t = np.arange(25)/.24
        e.axhline(0,lw=1.,color=GRID)
        traces = worst['trace']
        e.plot(t,traces['positive'],color=BLUE,lw=1.65,ls='--',label='Positive')
        e.plot(t,traces['negative'],color=ORANGE,lw=1.65,ls='--',label='Negative')
        e.plot(t,traces['mixture'],color=TEAL,lw=2.5,label='Mixture')
        e.plot(t,traces['measured'],color=INK,lw=1.75,marker='o',ms=3,label='Measured')
        e.set_xlim(0,100)
        low,high = e.get_ylim()
        e.set_ylim(low,high+.27*(high-low))
        e.set_xticks([0,25,50,75,100])
        e.set_xlabel('Time from measured peak (ms)',color=MUTED,fontsize=10)
        e.set_ylabel('Momentum (mN·m·s)',color=MUTED,fontsize=10)
        e.legend(frameon=False,ncol=4,loc='upper left',fontsize=9,columnspacing=1.6,handlelength=1.5,labelcolor=INK)
        info = rows[3]
        msg = (f"Four steps    /    {info['radius']['covered_layouts']} of {len(points)} errors fell inside the 90% radius. "
               f"The circled case reached {y[j]:.1f}°. V102 assigned it a {top['p']:.1%} chance of exceeding 30°.")
        fig.text(.064,.039,msg,color=INK,fontsize=11)
    fig.savefig(output,dpi=144,facecolor='white')
    plt.close(fig)
