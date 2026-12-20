"""Render V48 paired orientation intervals and fixed RGB-D acquisition controls."""
from argparse import ArgumentParser
from pathlib import Path

from pose_lab.audit import read
from recursive_lab.pack import _digest
from tools.pose_figure import GREEN, INK, PAPER, PURPLE, RULE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt


def render(root):
    scores = read(root/'scores.json')
    motion = read(root/'velocity.json')
    camera = read(root/'camera.json')
    if motion['scores'] != _digest(root/'scores.json') or camera['memory'] != scores['memory']:
        raise ValueError('Recompute the velocity and camera audits before plotting')
    primary = scores['cohorts'][scores['primary']]
    history = scores['history']
    fig = plt.figure(figsize=(16, 8.5), facecolor=PAPER)
    try:
        _label(fig, .04, .947, 'PHYSICAL AI SIMULATION LAB     /     V47–V48', 12, GREEN, True)
        _label(fig, .96, .947, 'Isaac Sim    •    120 Hz physics    •    10 Hz predictions', 12, SOFT, align='right')
        _label(fig, .04, .865, 'Long-range rotation remains sensitive to observation gaps', 24, bold=True)
        _line(fig, .04, .800, .96, INK, 1.2)
        _label(fig, .04, .749, 'A    Open loop for 84 seconds', 16, bold=True)
        _label(fig, .04, .693, 'V46 minus V48 absolute error (°). Positive values favor V48.', 12, SOFT)
        _label(fig, .545, .749, 'B    RGB-D replay across 24 worlds', 16, bold=True)
        _label(fig, .545, .693, 'Mean orientation error (°). Lower values are better.', 12, SOFT)
        ax = _axes(fig, [.177, .283, .307, .300])
        ax.grid(False)
        ax.grid(axis='x', color=RULE)
        ax.set(ylim=(-.5, 2.5), xlim=(-12.5, 7.), xticks=[-12, -9, -6, -3, 0, 3, 6], yticks=[])
        ax.axvline(0., lw=1.35, color=INK)
        for source, dy, color, title, x in ((primary, .15, GREEN, 'new worlds', .04),
                                             (history, -.15, PURPLE, 'historical worlds', .205)):
            _label(fig, x, .625, f'{source["worlds"]} {title}', 12, color, True)
            for j, field in enumerate(('angle_deg', 'repeat_body_deg', 'final_six_deg')):
                row = source['baseline_minus_full']['v46'][field]
                y = 2-j+dy
                ax.plot(row['ci95'], [y]*2, lw=3, color=color, solid_capstyle='round')
                ax.scatter([row['mean']], [y], s=75, ec=PAPER, color=color, zorder=3)
        for i, name in enumerate(('All poses', 'After repeats', 'Final six seconds')):
            _label(fig, .04, .533-.1*i, name, 12.2, INK, True)

        ax = _axes(fig, [.655, .283, .295, .300])
        ax.grid(False)
        ax.grid(axis='x', color=RULE)
        ax.set(ylim=(-.5, 2.5), xlim=(0., 13.6), xticks=[0, 3, 6, 9, 12], yticks=[])
        for label, dy, color, title, x in (('hold', .16, RUST, 'Hold measured pose', .545),
                                           ('full', -.16, GREEN, 'V48 prediction', .773)):
            _label(fig, x, .625, title, 12, color, True)
            for j, field in enumerate(('one_hz', 'adaptive', 'five_hz')):
                y = 2-j+dy
                angle = camera['means'][label][field]['angle_deg']
                ax.barh([y], [angle], .232, color=color, zorder=2)
                ax.text(angle+.23, y, f'{angle:.2f}', color=color, va='center', fontsize=11, weight='bold')
        for i, name in enumerate(('1 Hz', 'Adaptive', '5 Hz')):
            _label(fig, .545, .533-.1*i, name, 12.2, INK, True)
        _line(fig, .04, .218, .96)
        _label(fig, .04, .162, 'Repeated impacts in eight new worlds', 13.5, INK, True)
        _label(fig, .04, .109, 'Spin momentum error from logged 120 Hz velocities (mN·m·s)', 11.4, SOFT)
        for j, (key, name) in enumerate((('v46', 'V46'), ('full', 'V48'), ('after_one', 'Freeze after 1 s'))):
            value = motion['means'][key]['known_mass_repeated']
            _label(fig, .541+.146*j, .161, name, 11.7, SOFT)
            _label(fig, .541+.146*j, .108, f'{value:.4f}', 15, INK, True)
        _line(fig, .04, .071, .96)
        _label(fig, .04, .035, 'Intervals use 10,000 paired resamples of whole worlds.', 11, SOFT)
        _label(fig, .96, .035, 'Adaptive replay uses the frozen V46 schedule. Camera budgets differ by rate.',
               11, SOFT, align='right')
        fig.savefig(root/'rotation.png', dpi=130, facecolor=PAPER)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    render(cli.parse_args().root)
