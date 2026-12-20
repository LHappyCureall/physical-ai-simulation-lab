"""Build the V56 figure and self-contained browser from the verified primary layouts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from passage_lab.figure import _latency, _outcomes
from passage_lab.inspect_pairs import export, page
from pose_lab.audit import compare, read
from refine_lab.figure import BLUE, EDGE, LEFT, MID, RIGHT, checked
from tools.pose_figure import GREEN, INK, PAPER, SOFT, _label, _line
import matplotlib.pyplot as plt

from . import robot, score_terminal as late

POLICIES = (('v46', 'V46', BLUE), ('full', 'V56', GREEN))
VARIANTS = (('noback', 'No backward search'), ('noonset', 'No onset cost'),
            ('uniform', 'Uniform training'), ('noupdate', 'V51 response'), ('full', 'V56 full'))


def _recovery(fig, study, rows):
    _label(fig, MID, .758, 'B    The fifth push', 16, bold=True)
    columns = [.782, .844, .904, RIGHT]
    for x, title in zip(columns, ('At four', 'Gained', 'Lost', 'Final')):
        _label(fig, x, .704, title, 11., SOFT, align='right')
    _line(fig, MID, .685, RIGHT)
    for j, (mode, name, color) in enumerate(POLICIES):
        info = study[mode]
        stats = late.summary([r[mode] for r in rows])
        compare(stats, info['terminal'], mode)
        y = .65-.047*j
        _label(fig, MID, y, f"{name}    {stats['fifth']} fifth pushes", 11.7, color, True)
        counts = (stats['through_four'], stats['recovered'], stats['lost'], info['successes'])
        if counts[0]+counts[1]-counts[2] != counts[3]:
            raise ValueError('Inconsistent last push')
        for x, value in zip(columns, counts):
            _label(fig, x, y, str(value), 12., color, True, 'right')
    matching = study['paired']['v46_vs_full']['terminal']['pending_both']
    _line(fig, MID, .571, RIGHT)
    _label(fig, MID, .536, f"Both still safe and outside the goal after four pushes    {matching['layouts']} layouts",
           11.1, SOFT)
    for j, (mode, name, color) in enumerate(POLICIES):
        _label(fig, MID+.215*j, .49, f"{name}   {matching[mode]['recovered']} recovered", 11.7, color, True)


def _ablation(fig, study):
    _label(fig, LEFT, .398, 'C    Ablations', 16, bold=True)
    _label(fig, EDGE, .398, '8 separate paired layouts', 11.6, SOFT, align='right')
    columns = [.273, .347, .416, .488]
    for x, name in zip(columns, ('At four', 'Breaches', 'Final', 'P95 ms')):
        _label(fig, x, .347, name, 11.2, SOFT, align='right')
    _line(fig, LEFT, .329, EDGE)
    for j, (mode, name) in enumerate(VARIANTS):
        y = .302-.039*j
        info = study[mode]
        if mode == 'full':
            _line(fig, LEFT, y+.020, EDGE)
        style = dict(color=GREEN if mode == 'full' else INK, bold=mode == 'full')
        _label(fig, LEFT, y, name, 11.6, **style)
        values = (info['terminal']['through_four'], info['breaches'], info['successes'],
                  f"{info['search']['p95_ms']:.1f}")
        for x, v in zip(columns, values):
            _label(fig, x, y, str(v), 11.6, align='right', **style)
    _label(fig, LEFT, .093, 'At four counts joint passes through push four, including earlier stops.', 10.9, SOFT)


def render(primary, ablate, output):
    rows = checked(primary, [m for m, _, _ in POLICIES])
    checked(ablate, [m for m, _ in VARIANTS])
    if (len(rows), ablate['layouts']) != (108, 8):
        raise ValueError('Incomplete V56 blocks')
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, 'PHYSICAL AI SIMULATION LAB     /     V56', 12, GREEN, True)
        _label(fig, RIGHT, .949, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback', 12, SOFT, align='right')
        _label(fig, LEFT, .885, 'Last-push recovery across 108 paired layouts', 26, bold=True)
        _label(fig, LEFT, .832, 'Two scene families, 54 layouts each. The target must finish within 10 mm. '
               'Both neighbors must stay within 20 mm of reset at every 240 Hz tick.', 12., SOFT)
        _line(fig, LEFT, .799, RIGHT, INK, 1.2)
        _outcomes(fig, rows, primary, POLICIES, .55)
        _recovery(fig, primary, rows)
        _line(fig, LEFT, .444, RIGHT)
        _ablation(fig, ablate)
        _latency(fig, rows, primary, POLICIES, 120)
        _line(fig, LEFT, .062, RIGHT)
        _label(fig, LEFT, .032, 'Paired intervals resample layouts within scene families.    pp = percentage points.',
               10.4, SOFT)
        _label(fig, RIGHT, .032, 'Search time excludes image capture, servo updates and arm motion.',
               10.4, SOFT, align='right')
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


def _detail(action, trace, goal):
    if not trace:
        return {}
    leader = trace['finalists'][trace['selected']]
    miss = 1000*np.linalg.norm(np.asarray(leader['path'])[-1, 0, :2]-goal)
    line = f'Predicted queue miss {miss:.2f} mm'
    if 'learning' in trace:
        if trace['learning']['joint']:
            line += f" · {trace['predecessors']} predecessor positions"
        if trace['learning']['changed']:
            line += ' · Reranking changed the first command'
        if not leader['body']:
            scores = ' / '.join(f'{v:.2f}' for v in leader['event_p'])
            line += f' · Onset scores (0 / 1 / 2+) {scores}'
    return dict(detail=line)


def viewer(root, primary):
    payload = export(root, schedule=robot.protocol, detail=_detail)
    # The shared exporter uses the legacy V46 shapes. V56 has a different
    # footprint for each piece in each family, including the baseline.
    payload['shapes'] = {split.capitalize(): [(1000*c).round(3).tolist()
                                              for c in robot.arm_layout(split, 'paired')]
                         for split in ('low', 'high')}
    payload.update(versions=['V46', 'V56'], label=' · Terminal search')
    for shown, case in zip(payload['rows'], primary['cases'], strict=True):
        for trial, (mode, _, _) in zip(shown['pair'], POLICIES, strict=True):
            for search in case[mode]['searches']:
                if search['queue_length'] and search['body'] == 0:
                    frame = trial['frames'][search['stroke']+1]
                    frame['detail'] += f" · Measured onsets {search['target_onsets']}"
    (root/'inspect.html').write_text(page(payload), encoding='utf8', newline='\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    main, ablation = [read(args.root/f'scores/{name}.json') for name in ('paired', 'ablate')]
    render(main, ablation, args.root/'franka.png')
    viewer(args.root, main)
    print('Wrote franka.png and inspect.html')
