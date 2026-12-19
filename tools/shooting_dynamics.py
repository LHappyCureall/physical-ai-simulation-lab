"""Render V31 cohort means, ordinal impact windows and paired ablations."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pose_figure import GREEN, INK, PAPER, PURPLE, RULE, RUST, SOFT, _axes, _label, _line


BLUE = '#245f9c'
PALE = '#e6eee7'
GROUPS = (('s31five', 'Five bodies', 48, 5, 24),
          ('s31eight', 'Eight bodies', 16, 8, 84),
          ('s31confirm', 'Eight bodies · confirmation', 16, 8, 84))
CENTERS = (.326, .581, .836)
EPISODES = ('1', '2', '4', '8', '12')
LINES = (('v29', 'V29 baseline', RUST, 's', (0, (4, 2))),
         ('full', 'V31 full', BLUE, 'D', '-'),
         ('equal', 'Equal mix', GREEN, 'o', (0, (1.5, 1.8))))
ROWS = (('v29', 'V29 baseline', RUST),
        ('control', 'Uniform weights', INK),
        ('no_spin', 'Spin correction off', INK),
        ('full', 'V31 full', BLUE),
        ('equal', 'Equal mix', GREEN))
ABLATIONS = (('control_vs_full', 'Event weighting', PURPLE),
             ('no_spin_vs_full', 'Spin correction', BLUE))


def _read(root):
    rows = []
    for key, _, worlds, bodies, seconds in GROUPS:
        d = json.loads((root/f'scores/{key}.json').read_text(encoding='utf8'))
        m = d['capture']
        if (m['split'], m['worlds'], m['objects'], m['ticks']) != (key, worlds, bodies, seconds*120):
            raise ValueError(f'Unexpected cohort in {key}')
        for method, _, _ in ROWS:
            metrics = d['methods'][method]
            for unit in ('angle_deg', 'xyz_mm'):
                per_world = np.asarray(metrics[unit]['per_world'])
                if per_world.shape != (worlds,) or not np.isfinite(per_world).all():
                    raise ValueError('Invalid trajectory errors')
                np.testing.assert_allclose(metrics[unit]['mean'], per_world.mean(), atol=1.e-5)
            for count in EPISODES:
                event = metrics['impacts'][count]
                if event['world_ids'] != d['methods']['full']['impacts'][count]['world_ids']:
                    raise ValueError('Impact cohorts differ')
                np.testing.assert_allclose(event['angle_deg'], np.mean(event['by_world_deg']))
        for tag, _, _ in ABLATIONS:
            run = tag.removesuffix('_vs_full')
            diff = d['methods'][run]['angle_deg']['mean']-d['methods']['full']['angle_deg']['mean']
            np.testing.assert_allclose(d['paired'][tag]['angle_deg']['mean'], diff, atol=1.e-5)
        rows.append(d)
    if len({d['capture']['sha256'] for d in rows}) != len(rows):
        raise ValueError('Repeated capture')
    return rows


def _impact(fig, center, group, row, bounds):
    _, title, worlds, _, seconds = group
    _label(fig, center, .852, title, 14.4, INK, True, 'center')
    _label(fig, center, .818, f'{worlds} worlds   ·   {seconds} s', 11.6, SOFT, align='center')
    ax = _axes(fig, [center-.099, .605, .211, .175])
    ax.set_xlim(-.2, 4.2)
    ax.set_ylim(*bounds)
    ax.set_yticks(np.arange(bounds[0], bounds[1]+1, 20))
    ax.yaxis.set_major_formatter('{x:g}°')
    ax.set_xticks(range(5), [f'#{n}' for n in EPISODES])
    for key, _, color, marker, dash in LINES:
        values = [row['methods'][key]['impacts'][k]['angle_deg'] for k in EPISODES]
        ax.plot(range(5), values, color=color, marker=marker, ls=dash, lw=2.1, ms=6.1,
                mew=1.45, mfc=color if key == 'full' else PAPER)
    for i, key in enumerate(EPISODES):
        n = row['methods']['full']['impacts'][key]['worlds']
        ax.text(i, -.295, f'n={n}', transform=ax.get_xaxis_transform(), color=SOFT,
                fontsize=9.8, ha='center', va='top')


def _legend(fig):
    _label(fig, .031, .838, 'After each impact', 14.5, INK, True)
    _label(fig, .031, .795, 'Mean rotation error', 11.9, SOFT)
    _label(fig, .031, .767, 'during the next 1 s', 11.9, SOFT)
    for i, (key, name, color, marker, dash) in enumerate(LINES):
        y = .714-.046*i
        fig.add_artist(Line2D([.032, .047, .062], [y]*3, transform=fig.transFigure, markevery=[1],
                              color=color, marker=marker, ls=dash, ms=6.2, mew=1.5, lw=2.1,
                              mfc=color if key == 'full' else PAPER))
        _label(fig, .073, y, name, 12.4, color, True)
    _label(fig, .031, .574, '#  Impact number', 10.9, SOFT)
    _label(fig, .031, .546, 'n  Eligible worlds', 10.9, SOFT)


def _table(fig, records):
    _line(fig, .031, .514, .969)
    _label(fig, .031, .480, 'Full-run means', 14.3, INK, True)
    fig.add_artist(Rectangle((.021, .312), .958, .037, transform=fig.transFigure,
                             fc=PALE, ec='none', zorder=0))
    for j, (_, name, color) in enumerate(ROWS):
        _label(fig, .031, .443-.0375*j, name, 12.3, color, j in (0, 3, 4))
    for center, d in zip(CENTERS, records):
        for sign, key, title in [(-1, 'xyz_mm', 'Position · mm'), (1, 'angle_deg', 'Rotation · °')]:
            x = center+.057*sign
            _label(fig, x, .480, title, 11.3, SOFT, True, 'center')
            for j, (model, _, color) in enumerate(ROWS):
                value = d['methods'][model][key]['mean']
                _label(fig, x, .443-.0375*j, f'{value:.2f}', 12.7, color, j == 3, 'center')


def _ablation(fig, records):
    _line(fig, .031, .259, .969)
    _label(fig, .031, .226, 'Change in full-run rotation error', 14.4, INK, True)
    _label(fig, .968, .226, 'Error without component − V31 full   ·   Positive values favor V31 full',
           11.8, SOFT, align='right')
    extent = max(abs(v) for d in records for key, _, _ in ABLATIONS
                 for v in d['paired'][key]['angle_deg']['ci95'])
    limit = max(5, int(np.ceil(extent/5.))*5)
    for j, (_, title, color) in enumerate(ABLATIONS):
        _label(fig, .031, .180-.046*j, title, 12.3, color, True)
    for center, d in zip(CENTERS, records):
        ax = _axes(fig, [center-.100, .111, .155, .092])
        ax.grid(False)
        ax.set_ylim(-.5, 1.5)
        ax.set_yticks([])
        ax.set_xlim(-limit, limit)
        ax.set_xticks([-limit, 0, limit], [f'−{limit}°', '0°', f'+{limit}°'])
        ax.tick_params(axis='x', labelsize=10, pad=4)
        ax.axvline(0., color=SOFT, lw=1.05)
        for j, (key, _, color) in enumerate(ABLATIONS):
            gain = d['paired'][key]['angle_deg']
            lo, hi = gain['ci95']
            ax.hlines(1-j, lo, hi, color=color, lw=2.4)
            ax.vlines([lo, hi], .88-j, 1.12-j, color=color, lw=1.6)
            ax.plot(gain['mean'], 1-j, 'o', color=color, ms=7.3, mec=PAPER)
            _label(fig, center+.115, .180-.046*j, f"{gain['mean']:+.2f}°", 11.4, color, True, 'right')
    _line(fig, .031, .068, .969)
    _label(fig, .031, .035, 'Whiskers show paired 95% bootstrap intervals across worlds.', 10.8, SOFT)
    _label(fig, .968, .035, 'Equal mix averages V29 and V31 poses before geometric correction.',
           10.8, SOFT, align='right')


def draw(root):
    root = Path(root)
    data = _read(root)
    values = [row['methods'][method]['impacts'][n]['angle_deg']
              for row in data for method, *_ in LINES for n in EPISODES]
    bounds = (max(0, 20*np.floor((min(values)-4)/20)), 20*np.ceil((max(values)+4)/20))
    fig = plt.figure(figsize=(16.8, 11.3), facecolor=PAPER)
    _label(fig, .031, .944, 'Open-loop forecasts through repeated collisions', 23.5, INK, True)
    _label(fig, .968, .944, 'V31   /   ISAAC SIM', 12.8, RUST, True, 'right')
    _line(fig, .031, .899, .969)
    _legend(fig)
    for x, d, group in zip(CENTERS, data, GROUPS):
        _impact(fig, x, group, d, bounds)
    _table(fig, data)
    _ablation(fig, data)
    fig.savefig(root/'dynamics.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    draw(cli.parse_args().root)
