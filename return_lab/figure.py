"""Joint success and remaining undershoot following the third and fourth pushes."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from passage_lab import figure as previous
from pose_lab.audit import read
from tools.pose_figure import GREEN, SOFT, _axes, _label
from matplotlib.ticker import MaxNLocator, PercentFormatter

POLICIES = (('v46', 'V46', previous.BLUE), ('full', 'V48', GREEN))
ABLATIONS = (('noback', 'No backward cost'), ('nobranch', 'Executed data only'),
             ('noadapt', 'No adaptation'), ('full', 'V48 full'))


def _progress(fig, rows, primary):
    _label(fig, previous.MID, .758, 'B    More than 10 mm short', 16, bold=True)
    _label(fig, previous.RIGHT, .758, f'All {len(rows)} layouts', 11.6, SOFT, align='right')
    ax = _axes(fig, [.588, .557, .368, .15])
    peak = 0.
    for j, (mode, name, color) in enumerate(POLICIES):
        data = [row[mode] for row in rows]
        counts = [sum(r['after'][k]['longitudinal_mm'] < -10. for r in data) for k in ('3', '4')]
        counts.append(sum(r['longitudinal_mm'] < -10. for r in data))
        recorded = [primary[mode]['after'][k]['short_over_10_mm'] for k in ('3', '4')]
        np.testing.assert_array_equal(counts, recorded+[primary[mode]['short_over_10_mm']])
        rates = np.asarray(counts)/len(data)
        peak = max(peak, rates.max())
        bars = ax.bar(np.arange(3)+(j-.5)*.34, rates, width=.30, color=color)
        ax.bar_label(bars, labels=list(map(str, counts)), padding=3, color=color,
                     weight='bold', fontsize=11)
        _label(fig, previous.MID+.051*j, .49, name, 11.8, color, True)
    ax.set_xticks(range(3), ['After push 3', 'After push 4', 'Final'])
    ax.set_ylim(0., max(.2, peak*1.23))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    _label(fig, previous.RIGHT, .49, 'Early stops retain their last measured position.',
           10.9, SOFT, align='right')


def render(primary, ablate, output):
    previous.render(primary, ablate, output, policies=POLICIES, ablations=ABLATIONS,
                    target=.55, deadline=120, panel=_progress, title='V47–V48')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    render(read(args.root/'scores/paired.json'), read(args.root/'scores/ablate.json'),
           args.root/'franka.png')
