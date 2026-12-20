"""Plot the paired angular differences for the two 84 s world cohorts."""
from argparse import ArgumentParser
from pathlib import Path

from pose_lab.audit import read
from recursive_lab.pack import _digest
from tools.pose_figure import GREEN, INK, PAPER, PURPLE, RULE, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt

ROWS = (
    ('angle_deg', 'Overall orientation'),
    ('repeat_body_deg', 'After repeated impacts'),
    ('final_six_deg', 'Final six seconds'),
    ('increment_deg', 'All 100 ms increments'),
    ('repeat_increment_deg', 'Increments after repeats'),
)


def draw(root):
    data = read(root/'scores.json')
    motion = read(root/'motion.json')
    if motion['scores'] != _digest(root/'scores.json'):
        raise ValueError('Regenerate the motion audit first')
    test = data['open_loop'][data['primary']]
    history = motion['history']
    samples = [(test['baseline_minus_stable']['hard'], GREEN, .17),
               (history['v42_minus_stable'], PURPLE, -.17)]
    fig = plt.figure(figsize=(15, 7.4), facecolor=PAPER)
    try:
        _label(fig, .04, .946, 'PHYSICAL AI SIMULATION LAB     /     V45–V46', 12, GREEN, True)
        _label(fig, .96, .946, 'Isaac Sim     •     Eight bodies per world     •     84 s open loop',
               12, SOFT, align='right')
        _label(fig, .04, .86, 'Do smoother rotations reduce long-term drift?', 25, bold=True)
        _label(fig, .04, .783, 'Mean angular error in degrees, V42 minus V46. Positive values favor V46.',
               13, SOFT)
        _line(fig, .04, .734, .96, INK, 1.2)
        _label(fig, .04, .68, 'Paired differences', 14, bold=True)
        _label(fig, .29, .68, f'{test["worlds"]} new worlds', 13, GREEN, True)
        _label(fig, .47, .68, f'{history["worlds"]} historical worlds', 13, PURPLE, True)
        _label(fig, .96, .68, 'Mean [95% interval]', 13, SOFT, align='right')
        ax = _axes(fig, [.29, .177, .443, .452])
        ax.grid(False)
        ax.grid(axis='x', color=RULE)
        ax.set(xlim=(-3., 5.), ylim=(-.5, 4.5), yticks=[], xticks=range(-3, 6))
        ax.axvline(0., color=INK, lw=1.5)
        for i, (key, title) in enumerate(ROWS):
            y = len(ROWS)-i-1
            ypos = .177+.452*(y+.5)/len(ROWS)
            _label(fig, .04, ypos, title, 13, INK, True)
            for stats, color, dy in samples:
                low, high = stats[key]['ci95']
                mean = stats[key]['mean']
                ax.plot([low, high], [y+dy]*2, lw=3, color=color, solid_capstyle='round')
                ax.scatter([mean], [y+dy], s=75, edgecolors=PAPER, color=color, zorder=4)
                text = f'{mean:+.2f}    [{low:+.2f}, {high:+.2f}]'
                _label(fig, .96, ypos+.452*dy/len(ROWS), text, 11.7, color, True, 'right')
        _line(fig, .04, .095, .96)
        _label(fig, .04, .05, '10,000 paired resamples of whole worlds. Each world contributes equally.',
               11, SOFT)
        _label(fig, .96, .05, 'The final two rows measure rotation increments.', 11, SOFT, align='right')
        fig.savefig(root/'paired.png', dpi=140, facecolor=PAPER)
    finally:
        plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    draw(cli.parse_args().root)
