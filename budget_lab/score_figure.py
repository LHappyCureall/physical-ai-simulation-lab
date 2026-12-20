"""Publish a four-family V60 overview and the offline paired trajectory explorer."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from passage_lab.figure import _latency, _outcomes
from passage_lab.inspect_pairs import track, page
from pose_lab.audit import read
from pose_lab.geometry import CELL
from refine_lab.figure import BLUE, EDGE, LEFT, MID, RIGHT
from tools.pose_figure import GREEN, INK, PAPER, SOFT, _label, _line
import matplotlib.pyplot as plt

from . import robot
from .score_protocol import BASELINE, CONTROLS, DESIGN, FAMILIES, verify_cases

POLICIES = (('v46', 'V46', BLUE), ('full', 'V60', GREEN))
NAMES = ('No budget cost', 'No policy score', 'Frozen seed model', 'No search trimming', 'V60 full')


def checked(study, block):
    verify_cases(study, block)
    for m in DESIGN[block][2]:
        trials = [r[m] for r in study['cases']]
        results = np.array([[r['final_mm'], r['peak_mm']] for r in trials])
        if not np.isfinite(results).all() or results.min() < 0.:
            raise ValueError('Non-finite or negative errors')
        passed = (results[:, 0] <= 10.) & (results[:, 1] <= 20.)
        np.testing.assert_array_equal(passed, [r['success'] for r in trials])
        np.testing.assert_array_equal([len(trials), passed.sum(), (results[:, 1] > 20.).sum()],
                                      [study[m][k] for k in ('trials', 'successes', 'breaches')])
    return study['cases']


def _families(fig, study):
    _label(fig, MID, .758, 'B    Passes by scene', 16, bold=True)
    _label(fig, RIGHT, .758, '27 layouts per family', 11.6, SOFT, align='right')
    columns = (.69, .765, .84, .925)
    for x, heading in zip(columns, ('Push 3', 'Push 4', 'Final', 'Short')):
        _label(fig, x, .707, heading, 11.4, SOFT, align='center')
    _label(fig, MID, .707, 'V46', 11.4, BLUE, True)
    _label(fig, MID+.034, .707, '/', 11.4, SOFT)
    _label(fig, MID+.047, .707, 'V60', 11.4, GREEN, True)
    _line(fig, MID, .686, RIGHT)
    for j, family in enumerate((*FAMILIES, 'total')):
        y = .663-.037*j
        total = family == 'total'
        if total:
            _line(fig, MID, y+.02, RIGHT)
        _label(fig, MID, y, family.capitalize(), 11.9, bold=total)
        cases = [r for r in study['cases'] if total or r['split'] == family]
        info = study if total else study['cohorts'][family]
        for x in columns:
            _label(fig, x, y, '/', 10.9, SOFT, align='center')
        for (mode, _, color), align, sign in zip(POLICIES, ('right', 'left'), (-1, 1)):
            rows = [c[mode] for c in cases]
            values = [sum(r['after'][k]['passed'] for r in rows) for k in ('3', '4')]
            values += [sum(r['success'] for r in rows), sum(r['shortfall_mm'] > 10. for r in rows)]
            expected = info[mode]
            np.testing.assert_array_equal(values, [expected['progress']['through_three'],
                expected['terminal']['through_four'], expected['successes'], expected['short_over_10_mm']])
            for x, count in zip(columns, values):
                _label(fig, x+.007*sign, y, str(count), 11.8, color, total, align)
    _label(fig, MID, .479, 'Short counts trials finishing more than 10 mm behind the goal.', 10.7, SOFT)


def _controls(fig, study):
    _label(fig, LEFT, .398, 'C    Ablations', 16, bold=True)
    _label(fig, EDGE, .398, '8 separate matched layouts', 11.6, SOFT, align='right')
    columns = [.27, .346, .414, .492]
    for x, name in zip(columns, ('Push 4', 'Final', 'Breaches', 'P95 ms')):
        _label(fig, x, .347, name, 11.2, SOFT, align='right')
    _line(fig, LEFT, .329, EDGE)
    for j, (mode, name) in enumerate(zip(CONTROLS, NAMES, strict=True)):
        y, t = .302-.039*j, study[mode]
        if mode == 'full':
            _line(fig, LEFT, y+.020, EDGE)
        style = dict(color=GREEN if mode == 'full' else INK, bold=mode == 'full')
        _label(fig, LEFT, y, name, 11.6, **style)
        values = (t['terminal']['through_four'], t['successes'], t['breaches'], f"{t['search']['p95_ms']:.1f}")
        for x, value in zip(columns, values):
            _label(fig, x, y, str(value), 11.6, align='right', **style)
    _label(fig, LEFT, .093, 'Checkpoints include the last measured state of earlier stops.', 10.9, SOFT)


def render(primary, ablation, output):
    rows = checked(primary, 'paired')
    checked(ablation, 'ablate')
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, 'PHYSICAL AI SIMULATION LAB     /     V60', 12, GREEN, True)
        _label(fig, RIGHT, .949, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback', 12, SOFT, align='right')
        _label(fig, LEFT, .885, 'Five pushes across 108 paired layouts', 26, bold=True)
        _label(fig, LEFT, .832, 'Four new target shapes. The target must finish within 10 mm. '
               'Both neighbors must stay within 20 mm of reset at every 240 Hz tick.', 12., SOFT)
        _line(fig, LEFT, .799, RIGHT, INK, 1.2)
        _outcomes(fig, rows, primary, POLICIES, .65)
        _families(fig, primary)
        _line(fig, LEFT, .444, RIGHT)
        _controls(fig, ablation)
        _latency(fig, rows, primary, POLICIES, 100)
        _line(fig, LEFT, .062, RIGHT)
        _label(fig, LEFT, .032, 'Paired intervals resample layouts within scene families.    pp = percentage points.',
               10.4, SOFT)
        _label(fig, RIGHT, .032, 'Search time excludes image capture, servo updates and arm motion.',
               10.4, SOFT, align='right')
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


def payload(root, study):
    verify_cases(study, 'paired')
    hashes = read(root/'scores/sources.json')
    shapes = {s.capitalize(): [(1000*c).round(3).tolist() for c in robot.arm_layout(s)] for s in FAMILIES}
    rows = []
    for case in study['cases']:
        s, i = case['split'], case['case']
        pair = []
        for mode in BASELINE:
            stem = root/'paired'/s/f'{mode}-{i:03d}'
            for suffix in ('.npz', '.json'):
                path = stem.with_suffix(suffix)
                if digest(path) != hashes[path.relative_to(root).as_posix()]:
                    raise ValueError(f'Changed recording {path}')
            trial = track(stem, case[mode])
            for search in case[mode]['searches']:
                if not search['queue_length']:
                    continue
                frame = trial['frames'][search['stroke']+1]
                line = f"{search['proposed']} proposals · {search['verified']} reviewed"
                if not search['body']:
                    line += f" · Target contact onsets {search['target_onsets']}"
                if 'adjustments' in search:
                    metrics = search['adjustments']
                    line += (f" · Budget cost {1000*metrics['budget_cost_m']:+.2f} mm"
                             f" · Underpush cost {1000*metrics['underpush_cost_m']:.2f} mm")
                frame['detail'] = line
            pair.append(trial)
        if pair[0]['goal'] != pair[1]['goal']:
            raise ValueError('Different goals in a pair')
        rows.append(dict(name=f'{s.capitalize()}  {i:03d}', pair=pair))
    return dict(rows=rows, shapes=shapes, cell=1000*CELL, versions=['V46', 'V60'], label=' · Budget policy')


def viewer(root, study):
    html = page(payload(root, study))
    # Use the common renderer and filter before applying its outcome selector.
    marker = '<label for="group">Show</label>'
    scene = ('<label for="family">Scene</label><select id="family"><option value="">All scenes</option>'
             + ''.join(f'<option>{s.capitalize()}</option>' for s in FAMILIES) + '</select>')
    html = html.replace(marker, scene+marker).replace(
        'available=rows.filter(', "available=rows.filter(r=>r.name.startsWith(el('family').value)).filter(")
    html = html.replace('group.onchange=selectGroup;', "el('family').onchange=group.onchange=selectGroup;")
    html = html.replace("if(!item){el('plots')", "if(!item){el('position').textContent='No pushes';el('plots')")
    (root/'inspect.html').write_text(html, encoding='utf8', newline='\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    primary, controls = [read(args.root/f'scores/{name}.json') for name in ('paired', 'ablate')]
    render(primary, controls, args.root/'franka.png')
    viewer(args.root, primary)
    print('Wrote franka.png and inspect.html')
