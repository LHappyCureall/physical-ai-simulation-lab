"""Plot V139 prediction errors and risk on identical issued sequences."""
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
    fig.text(.06, .935, 'When does the world model anticipate a reversal?',
             fontsize=24, weight='bold', color=INK)
    fig.text(.06, .895, 'V140   /   Franka in Isaac Sim   /   Both predictors replay the same commands from the same measured poses.',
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
    for offset, key, tag, color in [(-.16, 'earlier', 'v135', MUTED), (.16, 'current', 'v139', TEAL)]:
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
    c = chart(.06, .118, 'Reversals after peak angular speed', 'Vertical angular momentum changes sign within 100 ms')
    d = chart(.558, .118, 'Refresh the starting observation', 'Each forecast ends at the same measured pose after push 5.')
    components = result['components'][:len(rows)]
    c.bar(x,[r['reversal']['observed'] for r in components],width=.46,color=TEAL,label='Observed')
    c.scatter(x,[r['reversal']['expected'] for r in components],s=70,marker='D',color=ORANGE,
              edgecolor='white',zorder=3,label='V139 expected')
    c.set_xticks(x,labels)
    c.set_ylim(0,c.get_ylim()[1]*1.24)
    c.legend(loc='upper left',framealpha=.94,edgecolor='none',ncol=2,labelcolor=INK)
    if points:
        refreshed = source['refresh']['by_start']
        for key,label,color in [('refresh_reference','V135',MUTED),('refresh','V139',TEAL)]:
            scores = [r['mean_deg'] for r in source[key]['by_start']]
            d.plot(range(4),scores,color=color,marker='o',lw=2.7,label=label)
        d.set_xticks(range(4),[f"Push {j+2}\nV139 {r['mean_deg']:.1f}°" for j,r in enumerate(refreshed)])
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
