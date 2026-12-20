"""Render the V52 comparison and an offline, stroke-aligned browser for every pair."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from passage_lab.figure import _controls, _latency, _outcomes
from passage_lab.inspect_pairs import export, page
from pose_lab.audit import compare, read
from refine_lab.figure import BLUE, EDGE, LEFT, MID, RIGHT, checked
from refine_lab.score_metrics import indices
from tools.pose_figure import GREEN, INK, PAPER, SOFT, _label, _line
import matplotlib.pyplot as plt

from . import robot
from .score_events import same_action

POLICIES = (('v46', 'V46', BLUE), ('full', 'V52', GREEN))
CONTROLS = (('noevent', 'Fixed event prior'), ('norotation', 'No yaw correction'),
            ('noreplay', 'No training replay'), ('full', 'V52 full'))


def _panel(fig, info):
    _label(fig, MID, .758, 'B    Same-action forecasts', 16, bold=True)
    _label(fig, RIGHT, .758, f'{info["strokes"]} target pushes', 11.6, SOFT, align='right')
    for x, heading in zip((.766, .843, RIGHT), ('Base', 'V52', 'Reduction')):
        _label(fig, x, .701, heading, 11.4, SOFT, align='right')
    _line(fig, MID, .68, RIGHT)
    for i, (unit, label) in enumerate((('mm', 'XY error (mm)'), ('deg', 'Rotation (°)'))):
        y, delta = .649-.080*i, info[unit]
        _label(fig, MID, y, label, 12.1, bold=True)
        _label(fig, .766, y, f'{delta["base"]:.2f}', 12., BLUE, align='right')
        _label(fig, .843, y, f'{delta["corrected"]:.2f}', 12., GREEN, align='right')
        _label(fig, RIGHT, y, f'{delta["improvement"]:+.2f}', 12., bold=True, align='right')
        if delta['ci95']:
            lo, hi = delta['ci95']
            _label(fig, RIGHT, y-.032, f'Paired 95% interval    [{lo:+.2f}, {hi:+.2f}]',
                   10.5, SOFT, align='right')
    _label(fig, MID, .490, f'Contact class accuracy   {info["accuracy"]:.1%}', 11.6, SOFT)
    _label(fig, RIGHT, .490, f'Brier score   {info["brier"]:.3f}', 11.6, SOFT, align='right')


def render(primary, ablate, output):
    rows = checked(primary, [m for m, _, _ in POLICIES])
    checked(ablate, [m for m, _ in CONTROLS])
    if (len(rows), ablate['layouts']) != (108, 8):
        raise ValueError('Expected complete V52 primary and ablation schedules')
    info = same_action([r['full'] for r in rows], indices(rows))
    compare(info, primary['full']['same_action'], 'same_action')
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, 'PHYSICAL AI SIMULATION LAB     /     V52', 12, GREEN, True)
        _label(fig, RIGHT, .949, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback',
               12, SOFT, align='right')
        _label(fig, LEFT, .885, 'Franka placement across 108 paired layouts', 26, bold=True)
        _label(fig, LEFT, .832, 'The target must finish within 10 mm after at most five pushes. '
               'Both neighbors must stay within 20 mm of reset at every 240 Hz tick.', 12.2, SOFT)
        _line(fig, LEFT, .799, RIGHT, INK, 1.2)
        _outcomes(fig, rows, primary, POLICIES, .55)
        _panel(fig, info)
        _line(fig, LEFT, .444, RIGHT)
        _controls(fig, ablate, CONTROLS)
        _latency(fig, rows, primary, POLICIES, 120)
        _line(fig, LEFT, .062, RIGHT)
        _label(fig, LEFT, .032, 'Paired intervals resample layouts within friction groups.    pp = percentage points.',
               10.4, SOFT)
        _label(fig, RIGHT, .032, 'Base and corrected forecasts use the same executed V52 command.',
               10.4, SOFT, align='right')
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


def annotate(action, trace, goal):
    if not trace:
        return {}
    leader = trace['finalists'][trace['selected']]
    miss = 1000*np.linalg.norm(np.asarray(leader['path'])[-1, 0, :2]-goal)
    line = f"Estimated friction {action['estimated_friction']:.2f} · Predicted queue miss {miss:.2f} mm"
    if 'learning' in trace:
        changed = trace['learning']['changed']
        line += ' · Changed first command' if changed else ' · Kept first command'
        if not leader['body']:
            event = leader['event_p'][2]
            yaw = np.degrees(leader['correction'][2])
            line += f' · P(2+ target contact onsets) {event:.1%} · Yaw update {yaw:+.2f}°'
    return dict(detail=line)


def viewer(root):
    payload = export(root, schedule=robot.protocol, detail=annotate)
    payload.update(versions=['V46', 'V52'], label=' · Event model')
    (root/'inspect.html').write_text(page(payload), encoding='utf8', newline='\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    reports = [read(args.root/f'scores/{name}.json') for name in ('paired', 'ablate')]
    render(*reports, args.root/'franka.png')
    viewer(args.root)
    print(f'Wrote franka.png and inspect.html with {reports[0]["layouts"]} paired layouts')
