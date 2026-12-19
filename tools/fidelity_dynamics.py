"""Render V33 cohort means, ordinal impact windows and paired ablations."""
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
GROUPS = (('f33five', 'Five bodies', 48, 5, 24),
          ('f33eight', 'Eight bodies', 16, 8, 84),
          ('f33confirm', 'Eight bodies · confirmation', 16, 8, 84))
CENTERS = (.326, .581, .836)
EPISODES = ('1', '2', '4', '8', '12')
LINES = (('v31', 'V31 baseline', RUST, 's', (0, (4, 2))),
         ('control', 'V33 control', PURPLE, '^', (0, (3, 2, 1, 2))),
         ('full', 'V33 full', BLUE, 'D', '-'),
         ('equal', 'Equal mix', GREEN, 'o', (0, (1.5, 1.8))))
ROWS = (('v31', 'V31 baseline', RUST),
        ('control', 'V33 control', PURPLE),
        ('full', 'V33 full', BLUE),
        ('equal', 'Equal mix', GREEN))
ABLATIONS = (('v31_vs_full', 'V31 − V33 full', RUST),
             ('control_vs_full', 'Control − V33 full', PURPLE))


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
    _label(fig, .031, .845, 'After each impact', 14.5, INK, True)
    _label(fig, .031, .795, 'Mean rotation error', 11.9, SOFT)
    _label(fig, .031, .767, 'during the next 1 s', 11.9, SOFT)
    for i, (key, name, color, marker, dash) in enumerate(LINES):
        y = .731-.041*i
        fig.add_artist(Line2D([.032, .047, .062], [y]*3, transform=fig.transFigure, markevery=[1],
                              color=color, marker=marker, ls=dash, ms=6.2, mew=1.5, lw=2.1,
                              mfc=color if key == 'full' else PAPER))
        _label(fig, .073, y, name, 12.4, color, True)
    _label(fig, .031, .574, '#  Impact number', 10.9, SOFT)
    _label(fig, .031, .546, 'n  Eligible worlds', 10.9, SOFT)


def _table(fig, records):
    _line(fig, .031, .514, .969)
    _label(fig, .031, .480, 'Full-run means', 14.3, INK, True)
    fig.add_artist(Rectangle((.021, .339), .958, .037, transform=fig.transFigure,
                             fc=PALE, ec='none', zorder=0))
    for j, (_, name, color) in enumerate(ROWS):
        _label(fig, .031, .438-.040*j, name, 12.3, color, j in (0, 2, 3))
    for center, d in zip(CENTERS, records):
        for sign, key, title in [(-1, 'xyz_mm', 'Position · mm'), (1, 'angle_deg', 'Rotation · °')]:
            x = center+.057*sign
            _label(fig, x, .480, title, 11.3, SOFT, True, 'center')
            for j, (model, _, color) in enumerate(ROWS):
                value = d['methods'][model][key]['mean']
                _label(fig, x, .438-.040*j, f'{value:.2f}', 12.7, color, j == 2, 'center')


def _ablation(fig, records):
    _line(fig, .031, .281, .969)
    _label(fig, .031, .250, 'Change in full-run rotation error', 14.4, INK, True)
    _label(fig, .968, .250, '95% paired bootstrap intervals   ·   Positive values favor V33 full',
           11.8, SOFT, align='right')
    extent = max(abs(v) for d in records for key, _, _ in ABLATIONS
                 for v in d['paired'][key]['angle_deg']['ci95'])
    limit = max(5, int(np.ceil(extent/5.))*5)
    for j, (_, title, color) in enumerate(ABLATIONS):
        _label(fig, .031, .206-.046*j, title, 12.3, color, True)
    for center, d in zip(CENTERS, records):
        ax = _axes(fig, [center-.100, .137, .155, .092])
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
            _label(fig, center+.115, .206-.046*j, f"{gain['mean']:+.2f}°", 11.4, color, True, 'right')
    _line(fig, .031, .096, .969)


def _local(fig, local):
    if local['windows'] != 96 or local['steps'] != 24:
        raise ValueError('Unexpected local test windows')
    _label(fig, .031, .066, 'Local rotation error', 12.4, INK, True)
    _label(fig, .031, .036, '96 starts   ·   200 ms  /  400 ms', 10.8, SOFT)
    for center, (name, title, color) in zip(CENTERS, ROWS[:3]):
        row = local['methods'][name]
        short, long = row['step_12']['angle_deg'], row['step_24']['angle_deg']
        _label(fig, center, .066, title, 12.1, color, True, 'center')
        _label(fig, center, .036, f'{short:.2f}°   /   {long:.2f}°', 12.1, color, False, 'center')


def draw(root):
    root = Path(root)
    data = _read(root)
    values = [row['methods'][method]['impacts'][n]['angle_deg']
              for row in data for method, *_ in LINES for n in EPISODES]
    bounds = (max(0, 20*np.floor((min(values)-4)/20)), 20*np.ceil((max(values)+4)/20))
    fig = plt.figure(figsize=(16.8, 12.1), facecolor=PAPER)
    _label(fig, .031, .956, 'Rotation drift through repeated collisions', 23.5, INK, True)
    _label(fig, .968, .956, 'V33   /   ISAAC SIM', 12.8, RUST, True, 'right')
    _label(fig, .031, .917, 'V33 control omits the added rotation and spin-drift losses.', 11.3, SOFT)
    _label(fig, .968, .917, 'Equal mix averages V31 and V33 poses before geometric correction.', 11.3, SOFT, align='right')
    _line(fig, .031, .888, .969)
    _legend(fig)
    for x, d, group in zip(CENTERS, data, GROUPS):
        _impact(fig, x, group, d, bounds)
    _table(fig, data)
    _ablation(fig, data)
    local = json.loads((root/'scores/local.json').read_text(encoding='utf8'))
    if local['source_sha256'] != data[0]['capture']['sha256']:
        raise ValueError('Mismatched local cohort')
    _local(fig, local)
    fig.savefig(root/'dynamics.png', dpi=135)
    plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    draw(cli.parse_args().root)
