"""Plot V142 prediction errors and risk on identical issued sequences."""
import numpy as np

from lateral_lab.spin_figure import INK, TEAL, ORANGE, MUTED, style


def draw(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    source = result['paired']['full']
    rows = [r for r in source['all'] if r['windows']]
    fig = plt.figure(figsize=(15, 10), facecolor='white')
    fig.text(.06, .935, 'Can friction help predict a change of spin?',
             fontsize=24, weight='bold', color=INK)
    fig.text(.06, .895, 'V144   /   Franka in Isaac Sim   /   Both predictors replay the same commands from the same measured poses.',
             fontsize=13, color=MUTED)

    def chart(x, y, title, subtitle):
        axes = fig.add_axes([x, y, .403, .224])
        style(axes)
        fig.text(x, y+.292, title, fontsize=16, weight='bold', color=INK)
        fig.text(x, y+.259, subtitle, fontsize=11.5, color=MUTED)
        return axes

    a = chart(.06, .536, 'Orientation error', 'Mean SO(3) angle in degrees with 95% layout intervals')
    b = chart(.558, .536, 'Expected and observed events', 'Each model forecasts its own count of errors over 30°.')
    x = np.arange(len(rows))
    labels = [f"{i+1} step"+('s' if i else '')+f"\n{r['windows']} windows" for i, r in enumerate(rows)]
    for offset, key, tag, color in [(-.16, 'earlier', 'v139', MUTED), (.16, 'current', 'v142', TEAL)]:
        mean = np.array([r[key]['mean'] for r in rows])
        ci = np.array([r[key]['ci95'] for r in rows])
        a.bar(x+offset, mean, width=.282, color=color, label=tag.upper())
        a.vlines(x+offset, ci[:, 0], ci[:, 1], color=INK, lw=1.3)
        a.scatter(x+offset, mean, c='white', edgecolor=INK, s=25, zorder=3)
        observed = [r['risk'][tag]['observed'] for r in rows]
        expected = [r['risk'][tag]['predicted'] for r in rows]
        b.bar(x+offset, observed, width=.282, color=color, label=tag.upper())
        b.scatter(x+offset, expected, c=ORANGE, s=60, marker='D', edgecolor='white', zorder=3)
    a.axhline(10., ls='--', c=ORANGE, lw=1.2, label='10° target')
    b.yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (a, b):
        ax.set_xticks(x, labels)
        ax.set_xlim(-.5, len(x)-.5)
        ax.set_ylim(0, ax.get_ylim()[1]*1.26)
        handles, names = ax.get_legend_handles_labels()
        if ax is b:
            handles.append(Line2D([], [], marker='D', c=ORANGE, ls='none'))
            names.append('Expected')
        ax.legend(handles, names, loc='upper left', ncol=3, framealpha=.94, edgecolor='none',
                  fontsize=10, labelcolor=INK, handlelength=1.6)

    points = result['four_steps']
    c = chart(.06, .118, 'Momentum reversals', 'Observed counts and V142 forecasts for each horizon')
    d = chart(.558, .118, 'Refresh the starting observation', 'Each forecast ends at the same measured pose after push 5.')
    components = result['components'][:len(rows)]
    for term,offset,color,caption in [('reversal',-.16,TEAL,'Inside push'),('switch',.16,MUTED,'Across pushes')]:
        pos = [i for i,r in enumerate(components) if r[term] is not None]
        c.bar(x[pos]+offset,[components[i][term]['observed'] for i in pos],
              width=.282,color=color,label=caption)
        c.scatter(x[pos]+offset,[components[i][term]['expected'] for i in pos],s=60,marker='D',
                  color=ORANGE,edgecolor='white',zorder=3)
    c.set_xticks(x,labels)
    c.set_ylim(0,c.get_ylim()[1]*1.26)
    handles,names = c.get_legend_handles_labels()
    handles.append(Line2D([],[],marker='D',c=ORANGE,ls='none'))
    c.legend(handles,names+['Expected'],loc='upper left',framealpha=.94,edgecolor='none',ncol=3,
             fontsize=10,labelcolor=INK,handlelength=1.6)
    if points:
        refreshed = source['refresh']['by_start']
        for key,label,color in [('refresh_reference','V139',MUTED),('refresh','V142',TEAL)]:
            scores = [r['mean_deg'] for r in source[key]['by_start']]
            d.plot(range(4),scores,color=color,marker='o',lw=2.7,label=label)
        d.set_xticks(range(4),[f"Push {j+2}\nV142 {r['mean_deg']:.1f}°" for j,r in enumerate(refreshed)])
        d.set_ylim(0,d.get_ylim()[1]*1.18)
        d.set_ylabel('Mean error in degrees',color=MUTED,fontsize=11)
        d.legend(loc='upper right',framealpha=.94,edgecolor='none',ncol=2,labelcolor=INK)
    else:
        d.set_axis_off()
        d.text(0., .5, 'No complete four-step trajectories.', color=INK)
    fig.text(.06, .025, f"Bottom right compares the same {len(points)} final poses. Later predictions use newer observations and have fewer pushes left to forecast.",
             color=MUTED, fontsize=11)
    fig.savefig(output, dpi=150, facecolor='white', format='png')
    plt.close(fig)
