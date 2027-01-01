"""V172. Keep the open-loop target separate from the adaptive restart diagnostic."""
import numpy as np

from lateral_lab.spin_figure import BLUE, INK, MUTED, ORANGE, TEAL, style


def draw(rollout, info, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panel = rollout['paired']['full']['reference']['all']
    adaptive = info['adaptive']
    rows = sorted(adaptive['rows'], key=lambda r: r['open_deg'])
    count = panel['4']['windows']
    if len(rows) != count or adaptive['layouts'] != count:
        raise ValueError('Mismatched four-step panel')
    fig = plt.figure(figsize=(15, 9.2), facecolor='white')
    fig.text(.055, .94, 'How well do adaptive triggers anticipate extreme turns?', fontsize=25, color=INK, weight='bold')
    fig.text(.056, .897, 'V172    /    Franka in Isaac Sim    •    Target rotation on the same issued commands',
             fontsize=13, color=MUTED)
    a = fig.add_axes((.067, .565, .39, .231))
    b = fig.add_axes((.555, .565, .38, .231))
    c = fig.add_axes((.067, .155, .868, .255))
    for ax in (a, b, c):
        style(ax)
        ax.set_ylabel('Mean error (°)' if ax != c else 'Error (°)', color=MUTED, labelpad=7)
        ax.axhline(10., ls='--', color=ORANGE, lw=1.1)

    def title(ax, value):
        ax.set_title(value, loc='left', pad=17, fontsize=15, color=INK, weight='bold')

    title(a, 'Open loop by forecast horizon')
    levels = [k for k in range(1, 5) if panel[str(k)]['windows']]
    for label, color, symbol, dx, model in (('before', MUTED, 's', -.07, 'V167'),
                                           ('after', TEAL, 'o', .07, 'V171')):
        values = [panel[str(k)]['rotation_deg'] for k in levels]
        if values:
            y = np.array([v[label] for v in values])
            ci = np.array([v[label+'_ci95'] for v in values])
            a.errorbar(np.asarray(levels)+dx, y, abs(ci.T-y), fmt=symbol, color=color,
                       elinewidth=1.7, capsize=5, label=model)
    if levels:
        a.legend(loc='upper left', frameon=False, ncol=2, fontsize=11)
    a.set_xticks(range(1, 5), [f"{k}    (n={panel[str(k)]['windows']})" for k in range(1, 5)])
    a.set_xlim(.5, 4.5)
    a.set_ylim(0., a.get_ylim()[1]*1.15)
    if count:
        changes = adaptive['open_vs_adaptive']
        np.testing.assert_allclose(changes['first'], panel['4']['rotation_deg']['after'], atol=1.e-5)
        title(b, f'Offline replay    /    {adaptive["restarts"]} of {count} paths restarted')
        y = [changes['first'], adaptive['matched_random_vs_adaptive']['first'], changes['second']]
        bars = b.bar(range(3), y, width=.58, color=(TEAL, '#89a4bb', BLUE))
        b.bar_label(bars, labels=[f'{v:.2f}°' for v in y], color=INK, fontsize=12, padding=6)
        b.set_ylim(0., max(*y, 10.)*1.23)
        b.set_xticks(range(3), ['Open loop', 'Matched random', 'Event trigger'])
        title(c, 'Four pushes, ordered by open-loop error')
        handles = [Line2D([], [], lw=0, marker=m, markersize=8, color=t, label=l)
                   for m, t, l in (('o', TEAL, 'Open loop'), ('D', BLUE, 'After restart'))]
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.95, .475),
                   frameon=False, ncol=2, fontsize=12, handletextpad=.2)
        x = np.arange(count)
        before = np.array([r['open_deg'] for r in rows])
        after = np.array([r['adaptive_deg'] for r in rows])
        used = np.array([r['restart_after'] is not None for r in rows])
        c.vlines(x, before, after, color='#95acbc', lw=2.2)
        c.scatter(x, before, s=33, color=TEAL, zorder=3)
        c.scatter(x[used], after[used], marker='D', s=26, color=BLUE, zorder=4)
        stride = max(1, int(np.ceil(count/40)))
        c.set_xticks(x[::stride], [f"{r['split'][0].upper()}{r['case']:02d}" for r in rows[::stride]],
                     rotation=45, ha='right')
        c.set_xlim(-.55, count-.45)
        c.set_ylim(bottom=-.03*c.get_ylim()[1])
    else:
        for ax in (b, c):
            ax.text(.5, .5, 'No complete four-push paths', ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
    fig.text(.067, .054, 'The dashed line marks 10°. Intervals resample whole layouts within scenes at 95% confidence.',
             color=MUTED, fontsize=11)
    fig.text(.067, .029, 'Offline replay allows one restart after a predicted event. Random timing matches the number of restarts at each push in each scene.',
             color=MUTED, fontsize=11)
    fig.savefig(output, dpi=135)
    plt.close(fig)
