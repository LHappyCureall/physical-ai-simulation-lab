"""Plot V50 contact occupancy, onset and rollout error from the checked records."""
from argparse import ArgumentParser
from pathlib import Path

from pose_lab.audit import read
from recursive_lab.pack import _digest
from tools.pose_figure import GREEN, INK, PAPER, PURPLE, RULE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt


def render(root):
    scores = read(root/'scores.json')
    diagnostic = read(root/'diagnostic.json')
    if diagnostic['scores'] != _digest(root/'scores.json'):
        raise ValueError('Recompute the diagnostic before plotting')
    fresh = scores['cohorts'][scores['primary']]
    history = scores['history']
    fig = plt.figure(figsize=(16, 8.5), facecolor=PAPER)
    try:
        _label(fig, .04, .947, 'PHYSICAL AI SIMULATION LAB     /     V50', 12, GREEN, True)
        _label(fig, .96, .947, 'Isaac Sim    •    8 bodies    •    84 seconds    •    10 Hz forecasts',
               12, SOFT, align='right')
        _label(fig, .04, .865, 'Contact ranking improves, but the model often misses the onset', 24, bold=True)
        _line(fig, .04, .800, .96, INK, 1.2)
        _label(fig, .04, .749, 'A    Contact ranking on eight new worlds', 16, bold=True)
        _label(fig, .04, .693, 'Average precision over body and time bins. Higher is better.', 12, SOFT)
        _label(fig, .535, .749, 'B    Open-loop orientation', 16, bold=True)
        _label(fig, .535, .693, 'V48 minus V50 absolute error (°). Positive values favor V50.', 12, SOFT)
        ax = _axes(fig, [.178, .283, .295, .300])
        ax.grid(False)
        ax.grid(axis='x', color=RULE)
        ax.set(ylim=(-.5, 2.5), xlim=(0., .475), xticks=[0., .1, .2, .3, .4], yticks=[])
        for key, dy, color, title, x in (('command', .16, RUST, 'Clock + recent command', .04),
                                         ('event', -.16, GREEN, 'V50', .311)):
            _label(fig, x, .625, title, 12, color, True)
            for j, field in enumerate(('contact', 'contact_after_one', 'onset')):
                y = 2-j+dy
                ap = diagnostic['event_checks'][field]['means'][key]['average_precision']
                ax.barh([y], [ap], .232, color=color, zorder=2)
                ax.text(ap+.008, y, f'{ap:.3f}', color=color, va='center', fontsize=11, weight='bold')
        for i, name in enumerate(('Any contact', 'Contact after 1 s', 'Onset only')):
            _label(fig, .04, .533-.1*i, name, 12.2, INK, True)

        ax = _axes(fig, [.67, .283, .285, .300])
        ax.grid(False)
        ax.grid(axis='x', color=RULE)
        ax.set(ylim=(-.5, 2.5), xlim=(-15., 11.), xticks=[-15, -10, -5, 0, 5, 10], yticks=[])
        ax.axvline(0., lw=1.35, color=INK)
        for source, dy, color, title, x in ((fresh, .15, GREEN, 'new worlds', .535),
                                            (history, -.15, PURPLE, 'historical worlds', .718)):
            _label(fig, x, .625, f'{source["worlds"]} {title}', 12, color, True)
            for j, field in enumerate(('angle_deg', 'repeat_body_deg', 'final_six_deg')):
                row = source['baseline_minus_event']['v48'][field]
                y = 2-j+dy
                ax.plot(row['ci95'], [y]*2, lw=3, color=color, solid_capstyle='round')
                ax.scatter([row['mean']], [y], s=75, ec=PAPER, color=color, zorder=3)
        for i, name in enumerate(('All poses', 'After repeats', 'Final six seconds')):
            _label(fig, .535, .533-.1*i, name, 12.2, INK, True)
        _line(fig, .04, .218, .96)
        _label(fig, .04, .162, 'Repeated impacts in the eight new worlds', 13.5, INK, True)
        _label(fig, .04, .109, 'Mean orientation error (°). Lower is better.', 11.4, SOFT)
        for j, (key, name) in enumerate((('v48', 'V48'), ('event', 'V50'), ('after_one', 'Freeze after 1 s'))):
            value = fresh['means'][key]['repeat_body_deg']
            _label(fig, .535+.146*j, .161, name, 11.7, SOFT)
            _label(fig, .535+.146*j, .108, f'{value:.2f}', 15, INK, True)
        _line(fig, .04, .071, .96)
        _label(fig, .04, .035, 'An onset follows at least 12 quiet ticks or starts a body’s first contact.', 11, SOFT)
        _label(fig, .96, .035, '95% intervals use 10,000 paired resamples of whole worlds.', 11, SOFT, align='right')
        fig.savefig(root/'rotation.png', dpi=130, facecolor=PAPER)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    render(cli.parse_args().root)
