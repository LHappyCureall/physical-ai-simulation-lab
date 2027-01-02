"""V176. Open-loop error by depth and paired outcomes on complete paths."""
import numpy as np

from lateral_lab.spin_figure import BLUE, INK, MUTED, ORANGE, TEAL, style


def draw(rollout, info, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    full = rollout['paired']['full']
    panel = full['reference']['all']
    rows = []
    for c in full['cases']:
        if len(c['windows']) != 4:
            continue
        window = c['windows'][0]['steps']
        if len(window) != 4:
            raise ValueError('Truncated four-step forecast')
        last = window[-1]
        rows.append((last['rotation_reference_deg'], last['rotation_after_deg'],
                     f"{c['split'][0].upper()}{c['case']:02d}"))
    rows.sort()
    n = len(rows)
    if n != panel['4']['windows'] or n != info['adaptive']['layouts']:
        raise ValueError('Mismatched complete paths')
    fig = plt.figure(figsize=(15, 9.2), facecolor='white')
    fig.text(.055, .94, 'How does rotation error grow across four pushes?', fontsize=25, color=INK, weight='bold')
    fig.text(.056, .897, 'V176    /    Franka in Isaac Sim    •    Same commands, one initial RGB-D state, no restarts',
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

    title(a, 'All issued windows')
    levels = [k for k in range(1, 5) if panel[str(k)]['windows']]
    for label, color, symbol, dx, model in (('before', MUTED, 's', -.07, 'V171'),
                                           ('after', TEAL, 'o', .07, 'V175')):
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
    if n:
        title(b, f'The same {n} complete paths at every step')
        for label, color, symbol, model in (('first', MUTED, 's', 'V171'), ('second', TEAL, 'o', 'V175')):
            y = [r['complete']['angle'][label] for r in info['components']]
            b.plot(range(1, 5), y, color=color, marker=symbol, lw=2., label=model)
        b.set_ylim(0., b.get_ylim()[1]*1.27)
        b.set_xticks(range(1, 5), ['Step 1', 'Step 2', 'Step 3', 'Step 4'])
        b.set_xlim(.75, 4.25)
        b.legend(loc='upper left', frameon=False, ncol=2, fontsize=11)
        before, after, labels = zip(*rows)
        np.testing.assert_allclose([np.mean(before), np.mean(after)],
                                   [panel['4']['rotation_deg'][k] for k in ('before', 'after')], atol=1.e-5)
        title(c, 'Four-step error by layout, ordered by V171 error')
        x = np.arange(n)
        c.vlines(x, before, after, color='#95acbc', lw=2.2)
        c.scatter(x, before, marker='s', s=34, color=MUTED, label='V171', zorder=3)
        c.scatter(x, after, s=24, color=BLUE, label='V175', zorder=4)
        c.legend(loc='upper right', bbox_to_anchor=(1.02, 1.22), frameon=False, ncol=2, fontsize=12)
        stride = max(1, int(np.ceil(n/40)))
        c.set_xticks(x[::stride], labels[::stride], rotation=45, ha='right')
        c.set_xlim(-.55, n-.45)
        c.set_ylim(bottom=-.03*c.get_ylim()[1])
    else:
        for ax in (b, c):
            ax.text(.5, .5, 'No complete four-push paths', ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
    fig.text(.067, .054, 'The dashed line marks 10°. Intervals resample whole layouts within scenes at 95% confidence.',
             color=MUTED, fontsize=11)
    fig.text(.067, .029, 'All errors measure full 3D orientation. Only paths with four commands after the probe contribute to the last step.',
             color=MUTED, fontsize=11)
    fig.savefig(output, dpi=135)
    plt.close(fig)
