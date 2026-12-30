"""Show the complete four-action population alongside shorter horizons."""
import numpy as np
from lateral_lab.spin_figure import INK, TEAL, ORANGE, MUTED, GRID, style


def draw(rollout,info,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panel = rollout['paired']['full']['reference']['all']
    complete = panel['4']['windows']
    fig = plt.figure(figsize=(15,9.2),facecolor='white')
    fig.text(.054,.944,'Can angular momentum predict the next turn?',fontsize=25,color=INK,weight='bold')
    fig.text(.055,.900,'V152    /    One RGB-D start per forecast. Both models receive the same issued commands.',
             fontsize=13,color=MUTED)
    handles = [Line2D([],[],lw=0,marker=m,markersize=9,color=c,label=l)
               for c,m,l in ((MUTED,'o','V148'),(TEAL,'D','V150'))]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.95,.962),frameon=False,
               ncol=2,columnspacing=1.25,handletextpad=.2,fontsize=13)
    a = fig.add_axes((.065,.565,.398,.236))
    b = fig.add_axes((.553,.565,.389,.236))
    d = fig.add_axes((.065,.148,.877,.285))
    for ax in (a,b,d):
        style(ax)
        ax.set_ylabel('Mean error (°)' if ax!=d else 'Error (°)',color=MUTED,labelpad=7)
    def title(ax,label):
        ax.set_title(label,loc='left',fontsize=15,color=INK,pad=16,weight='bold')
    title(a,'Open loop by horizon')
    title(b,'Four actions by scene')
    title(d,f'All {complete} four-action forecasts, ordered by V148 error')
    valid = [k for k in ('1','2','3','4') if panel[k]['windows']]
    for j,color,symbol,dx in [('before',MUTED,'o',-.073),('after',TEAL,'D',.073)]:
        x = np.array([int(k) for k in valid])+dx
        y = np.array([panel[k]['rotation_deg'][j] for k in valid])
        ci = np.array([panel[k]['rotation_deg'][j+'_ci95'] for k in valid])
        if valid:
            a.errorbar(x,y,abs(ci.T-y),fmt=symbol,capsize=5,elinewidth=1.7,color=color)
    a.axhline(10,color=ORANGE,ls='--',lw=1.)
    a.set_xticks(range(1,5),[f"{k}    (n={panel[str(k)]['windows']})" for k in range(1,5)])
    a.set_xlim(.5,4.5)
    a.set_ylim(bottom=0)
    if not complete:
        for ax in (b,d):
            ax.text(.5,.5,'No complete four-action forecast',ha='center',va='center',transform=ax.transAxes)
            ax.set_axis_off()
    else:
        groups = info['components'][3]['by_scene']
        names = ['low','high','west','east']
        for j,name in enumerate(names):
            if groups[name]['windows']:
                r = groups[name]['angle']
                b.plot([j-.09,j+.09],[r['first'],r['second']],lw=2,color=GRID)
                b.plot(j-.09,r['first'],'o',color=MUTED)
                b.plot(j+.09,r['second'],'D',color=TEAL)
                b.text(j+.09,r['second'],f"    {r['second']:.1f}°",color=TEAL,fontsize=11,va='center')
        b.axhline(10,color=ORANGE,ls='--',lw=1.)
        b.set_xticks(range(4),[f"{k.title()}    (n={groups[k]['windows']})" for k in names])
        b.set_xlim(-.45,3.78)
        b.set_ylim(0,b.get_ylim()[1]*1.09)
        rows = []
        for old,new in zip(info['refresh_reference']['rows'],info['refresh']['rows'],strict=True):
            if (old['split'],old['case'])!=(new['split'],new['case']):
                raise ValueError('Mismatched four-step layouts')
            rows.append((old['forecasts_deg'][0],new['forecasts_deg'][0],old['split'],old['case']))
        rows.sort()
        x = np.arange(len(rows))
        y,z = np.asarray([r[:2] for r in rows]).T
        d.vlines(x,y,z,lw=2,color='#88aaa8')
        d.scatter(x,y,s=32,color=MUTED,zorder=3)
        d.scatter(x,z,s=24,color=TEAL,marker='D',zorder=4)
        d.axhline(10,color=ORANGE,ls='--',lw=1.)
        stride = max(1,int(np.ceil(len(rows)/40)))
        d.set_xticks(x[::stride],[f'{s[0].upper()}{i:02d}' for _,_,s,i in rows[::stride]],
                     rotation=45,ha='right')
        d.set_xlim(-.6,len(rows)-.4)
        d.set_ylim(bottom=-.03*d.get_ylim()[1])
    fig.text(.065,.042,'Dashed line at 10°. Intervals show 95% bootstrap estimates by layout. Labels identify the scene and case.',
             color=MUTED,fontsize=11)
    fig.savefig(output,dpi=135)
    plt.close(fig)
