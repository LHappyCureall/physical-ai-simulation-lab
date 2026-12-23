"""V80 figures and standalone inspector for every matched arm execution."""
from argparse import ArgumentParser
from pathlib import Path

from cycle_lab import score_figure as cycle
from pose_lab.audit import read
from stage_lab import score_figure as stage
from tools.pose_figure import GREEN, INK, PAPER, RULE, RUST, SOFT, _axes, _label, _line
import matplotlib.pyplot as plt

from . import robot
from .score_protocol import CONTROLS, DESIGN, MARGIN_MM, changes, verify_cases
from .score_report import check, check_reference


POLICIES = (('v46', 'V46', cycle.BLUE), ('full', 'V80', GREEN))
NAMES = ('No V77 travel', 'No world update', 'No V79 costs', 'No guard', 'V80 full')
VARIANTS = {'noreach':'V77 travel cost', 'noworld':'World update', 'bare':'Travel and world',
            'v74':'V78 spin update', 'nolearn':'V79 costs', 'norisk':'Risk cost'}


def checked(study, block):
    verify_cases(study, block)
    for mode in DESIGN[block][2]:
        check([r[mode] for r in study['cases']], study[mode])
    return study['cases']


def payload(root, study):
    data = stage.payload(root, study, bench=robot, version='V80')
    for entry, case in zip(data['rows'], study['cases'], strict=True):
        frames = entry['pair'][1]['frames']
        for mode, side in zip(('v46', 'full'), entry['pair'], strict=True):
            for k, event in enumerate(case[mode]['post_probe'], 2):
                side['frames'][k]['detail'] += f" · Approach clearance {event['gap_mm']:.2f} mm"
                if mode == 'full' and event['gap_mm'] < MARGIN_MM-1.e-7:
                    entry['tags'].append('near')
        for s in case['full']['searches']:
            if not s['queue_length']:
                continue
            frame = frames[s['stroke']+1]
            frame['detail'] += f" · {s['drive_rays']} inverse proposals · {s['unsafe_removed']} screened out for clearance"
            if s['drive_selected']:
                entry['tags'].append('inverse')
                frame['detail'] += " · Matched inverse proposal"
            if s['stroke'] == 3:
                residue = s['adjustments']['residual_mm']
                frame['detail'] += f" · Predicted residual after one more push {residue:.2f} mm"
                if residue > 10.:
                    entry['tags'].append('short')
            effect = changes(s)
            labels = [name for key, name in VARIANTS.items() if effect[key]['command']]
            entry['tags'].extend(key for key in VARIANTS if effect[key]['command'])
            if labels:
                frame['detail'] += ' · Removing the following changed the command — '+', '.join(labels)
    return data


def viewer(root, study):
    labels = dict(inverse='V80 matched an inverse proposal', near='V80 approach below 6 mm',
                  short='V80 predicted too little travel after push 4')
    labels.update({key:'Reranking changed without '+name for key, name in VARIANTS.items()})
    extra = ''.join(f'<option value="{key}">{label}</option>' for key, label in labels.items())
    stage.viewer(root, study, version='V80', data=payload(root, study), extra=extra)


def ranking(study, forecasts, output):
    """Separate command sensitivity from forecast error on a paired sequence."""
    check_reference(study, forecasts)
    fig = plt.figure(figsize=(15, 7.6), facecolor=PAPER)
    try:
        left, mid, right = .037, .565, .963
        _label(fig, left, .94, 'PHYSICAL AI SIMULATION LAB   /   V80', 12, GREEN, True)
        _label(fig, right, .94, 'Franka Panda    •    108 layouts', 12, SOFT, align='right')
        _label(fig, left, .854, 'Which model changes the next command?', 25, bold=True)
        _label(fig, left, .784, 'The controller ranks the same feasible candidates again. '
               'The forecast check uses the same recorded motions for both models.', 12.6, SOFT)
        _line(fig, left, .736, right, INK)
        _label(fig, left, .674, 'A    First commands that changed', 15.7, bold=True)
        _label(fig, mid, .674, 'B    V78 reduction in SO(3) error vs V74', 15.7, bold=True)
        t = study['full']['rerank']
        columns = [.250, .316, .382, .448, .516]
        tables = [t['by_push'][str(i)] for i in range(2, 6)]+[t['overall']]
        _label(fig, left, .592, 'Removed term', 12, SOFT)
        for x, label in zip(columns, ['Push 2', 'Push 3', 'Push 4', 'Push 5', 'All']):
            _label(fig, x, .592, label, 12, SOFT, align='right')
        _line(fig, left, .561, columns[-1])
        for j, (key, name) in enumerate(VARIANTS.items()):
            y = .532-.047*j
            _label(fig, left, y, name, 12)
            for i, (x, table) in enumerate(zip(columns, tables)):
                c = table['changed'][key]['commands']
                _label(fig, x, y, str(c), 12, GREEN if i == 4 else INK, i == 4, 'right')
        _line(fig, left, .272, columns[-1])
        _label(fig, left, .227, 'Issued commands', 12, bold=True)
        for x, table in zip(columns, tables):
            _label(fig, x, .227, str(table['selected']), 12, bold=True, align='right')
        ax = _axes(fig, [.617, .270, .333, .306])
        ax.axhline(0., color=INK, lw=1.1)
        ticks = []
        for h in range(1, 5):
            item = forecasts['reference']['all'][str(h)]
            ticks.append(f"{h} push"+('es' if h > 1 else '')+f"\nn = {item['windows']}")
            if item['windows']:
                vals = item['rotation_deg']
                lo, hi = vals['ci95']
                d = vals['improvement']
                color = GREEN if d >= 0. else RUST
                ax.vlines(h, lo, hi, lw=2., color=color)
                ax.plot([h, h], [lo, hi], '_', ms=11, mew=2., color=color)
                ax.scatter([h], [d], s=72, c=color, edgecolors=PAPER, zorder=3)
        ax.set(xlim=(.55, 4.45), xticks=range(1, 5), xticklabels=ticks)
        ax.yaxis.set_major_formatter('{x:g}°')
        _line(fig, left, .159, right, RULE)
        _label(fig, left, .110, 'Each row reranks a fixed set of candidates. The counts overlap.', 11.4, SOFT)
        _label(fig, left, .061, 'Only the original commands ran in these 108 trials.', 11.4, SOFT)
        _label(fig, mid, .110, 'Positive values favor V78. Each dot uses all available windows.', 11.4, SOFT)
        _label(fig, mid, .061, 'Intervals resample matched layouts within families at 95%.', 11.4, SOFT)
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


def render(primary, ablation, output):
    cycle.render(primary, ablation, output, policies=POLICIES, controls=CONTROLS, names=NAMES,
                 auditor=checked, long_tail=True)


def rollout(report, output):
    cycle.rollout(report, output, version='V80')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    primary, controls = [read(args.root/f'scores/{name}.json') for name in ('paired', 'ablate')]
    forecast = read(args.root/'rollout.json')['paired']['full']
    render(primary, controls, args.root/'franka.png')
    viewer(args.root, primary)
    rollout(forecast, args.root/'rollout.png')
    ranking(primary, forecast, args.root/'ranking.png')
    print('Wrote franka.png, rollout.png, ranking.png and inspect.html')
