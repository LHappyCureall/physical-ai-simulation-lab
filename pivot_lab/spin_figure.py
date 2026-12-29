"""Plot V135 prediction errors and risk on identical issued sequences."""
import numpy as np

from lateral_lab.spin_figure import INK, TEAL, BLUE, ORANGE, MUTED, style


def draw(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    source = result['paired']['full']
    rows = [r for r in source['all'] if r['windows']]
    fig = plt.figure(figsize=(15, 10), facecolor='white')
    fig.text(.06, .935, 'How does a fresh observation change the final angle error?',
             fontsize=24, weight='bold', color=INK)
    fig.text(.06, .895, 'V136   /   Franka in Isaac Sim   /   Both predictors replay the same commands from the same measured poses.',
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
    for offset, key, tag, color in [(-.16, 'earlier', 'v131', MUTED), (.16, 'current', 'v135', TEAL)]:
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

    points = sorted(result['four_steps'], key=lambda r:(r['p'], r['index']))
    c = chart(.06, .118, 'Four-step V135 errors', 'Layouts ordered by predicted probability of a large error')
    d = chart(.558, .118, 'Refresh the starting observation', 'Each forecast ends at the same measured pose after push 5.')
    if points:
        err = np.array([r['error'] for r in points])
        rad = np.array([r['radius'] for r in points])
        z = np.arange(len(err))
        pos = np.unique(np.round(np.linspace(0, len(z)-1, min(6, len(z)))).astype(int))
        c.axhline(30., lw=1.2, ls='--', color=ORANGE)
        c.bar(z, rad, width=.76, color='#c6d3fe', label='90% radius')
        c.scatter(z, err, color=np.where(err > rad, ORANGE, TEAL), edgecolor='white',
                  s=42, zorder=3, label='Error')
        c.set_xlim(-.9, len(z)-.1)
        c.set_ylim(0, max(32., np.max(err), np.max(rad))*1.23)
        c.set_xticks(pos, [f"{points[j]['p']:.1%}" for j in pos])
        c.legend(loc='upper left', framealpha=.94, edgecolor='none', ncol=2, labelcolor=INK)
        refreshed = source['refresh']['by_start']
        for q in source['refresh']['rows']:
            d.plot(range(4), q['forecasts_deg'], color='#b7c8d4', alpha=.56, lw=1.)
        values = [r['mean_deg'] for r in refreshed]
        d.plot(range(4), values, color=BLUE, marker='o', lw=2.7)
        d.set_xticks(range(4), [f"Push {j+2}\nMean {v:.1f}°" for j, v in enumerate(values)])
        d.set_ylim(bottom=0.)
        for ax in (c, d):
            ax.set_ylabel('Degrees', color=MUTED, fontsize=11)
    else:
        for ax in (c, d):
            ax.set_axis_off()
            ax.text(0., .5, 'No complete four-step trajectories.', color=INK)
    fig.text(.06, .025, f"Bottom panels use the {len(points)} layouts with all four post-probe actions. Orange points exceed the predicted radius. Blue tracks the mean.",
             color=MUTED, fontsize=11)
    fig.savefig(output, dpi=150, facecolor='white', format='png')
    plt.close(fig)
