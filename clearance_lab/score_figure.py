"""Export a V64 research figure and a standalone player for the recorded pairs."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt

from object_lab.observations import digest
from passage_lab.figure import _latency, _outcomes
from passage_lab.inspect_pairs import track, page
from pose_lab.audit import read
from pose_lab.geometry import CELL
from refine_lab.figure import BLUE, EDGE, LEFT, MID, RIGHT
from tools.pose_figure import GREEN, INK, PAPER, SOFT, _label, _line

from . import robot
from .score_protocol import BASELINE, CONTROLS, DESIGN, FAMILIES, finish, verify_cases
from .score_report import check

POLICIES = (('v46', 'V46', BLUE), ('full', 'V64', GREEN))
NAMES = ('Original probe', 'No expansion', 'No reach score', 'Seed model', 'V64 full')


def checked(study, block):
    verify_cases(study, block)
    for mode in DESIGN[block][2]:
        check([r[mode] for r in study['cases']], study[mode])
    return study['cases']


def _families(fig, study):
    _label(fig, MID, .758, 'B    From probe to goal', 16, bold=True)
    _label(fig, RIGHT, .758, '27 layouts per family', 11.6, SOFT, align='right')
    columns = (.69, .766, .843, .925)
    for x, title in zip(columns, ('Early', 'Push 4', 'Rescued', 'Final')):
        _label(fig, x, .707, title, 11.4, SOFT, align='center')
    _label(fig, MID, .707, 'V46', 11.4, BLUE, True)
    _label(fig, MID+.034, .707, '/', 11.4, SOFT)
    _label(fig, MID+.047, .707, 'V64', 11.4, GREEN, True)
    _line(fig, MID, .686, RIGHT)
    for j, family in enumerate((*FAMILIES, 'total')):
        y = .663-.037*j
        total = family == 'total'
        if total:
            _line(fig, MID, y+.02, RIGHT)
        _label(fig, MID, y, family.capitalize(), 11.9, bold=total)
        info = study if total else study['cohorts'][family]
        for x in columns:
            _label(fig, x, y, '/', 10.9, SOFT, align='center')
        for (mode, _, color), align, sign in zip(POLICIES, ('right', 'left'), (-1, 1)):
            stats = info[mode]
            values = [stats['probe']['any_early'], stats['terminal']['through_four'],
                      stats['terminal']['recovered'], stats['successes']]
            for x, count in zip(columns, values):
                _label(fig, x+.007*sign, y, str(count), 11.8, color, total, align)
    _label(fig, MID, .479, 'Early counts probes that touched a body before the first sweep.', 10.7, SOFT)


def _controls(fig, study):
    _label(fig, LEFT, .398, 'C    Ablations', 16, bold=True)
    _label(fig, EDGE, .398, f"{study['layouts']} separate matched layouts", 11.6, SOFT, align='right')
    columns = [.24, .325, .407, .492]
    for x, name in zip(columns, ('Early', 'Passes', 'Breaches', 'P95 ms')):
        _label(fig, x, .347, name, 11.2, SOFT, align='right')
    _line(fig, LEFT, .329, EDGE)
    for j, (mode, name) in enumerate(zip(CONTROLS, NAMES, strict=True)):
        y, t = .302-.039*j, study[mode]
        if mode == 'full':
            _line(fig, LEFT, y+.020, EDGE)
        style = dict(color=GREEN if mode == 'full' else INK, bold=mode == 'full')
        _label(fig, LEFT, y, name, 11.6, **style)
        values = (t['probe']['any_early'], t['successes'], t['breaches'], f"{t['search']['p95_ms']:.2f}")
        for x, value in zip(columns, values):
            _label(fig, x, y, str(value), 11.6, align='right', **style)
    _label(fig, LEFT, .093, 'Rescued counts layouts that go from failing to passing on push five.', 10.9, SOFT)


def render(primary, ablation, output):
    rows = checked(primary, 'paired')
    checked(ablation, 'ablate')
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, 'PHYSICAL AI SIMULATION LAB     /     V64', 12, GREEN, True)
        _label(fig, RIGHT, .949, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback', 12, SOFT, align='right')
        _label(fig, LEFT, .885, 'Contact clearance and final pushes on 108 paired layouts', 26, bold=True)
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
            probe = case[mode]['probe']
            if probe['executed']:
                contact = 'Early contact' if probe['any_early'] else 'Clear approach'
                shift = f"{probe['shift_mm']:.1f} mm target motion"
                note = ''
                if probe['modified']:
                    gap = probe['clearance']
                    note = f" · Probe clearance {gap['before_mm']:.2f} → {gap['after_mm']:.2f} mm"
                trial['frames'][1]['detail'] = f'{contact} · {shift}{note}'
            for search in case[mode]['searches']:
                if not search['queue_length']:
                    continue
                frame = trial['frames'][search['stroke']+1]
                line = (f"{search['proposed']} proposals · {search['verified']} reviewed"
                        f" · {search['allowed']} feasible")
                if 'adjustments' in search:
                    line += f" · Estimated chance of a joint pass {search['adjustments']['reach']:.1%}"
                    if search['adaptive']:
                        line += f" · {search['extra_rays']} extra rays"
                if search['stroke'] == 4:
                    best = case[mode]['after']['4']['best_queue_mm']
                    line += f" · Best predicted error {best:.2f} mm"
                frame['detail'] = line
            pair.append(trial)
        if pair[0]['goal'] != pair[1]['goal']:
            raise ValueError('Different goals in a pair')
        tags = []
        if any(case[m]['probe'].get('any_early') for m in BASELINE):
            tags.append('early')
        if case['full']['probe']['modified']:
            tags.append('changed')
        tags.append(finish(case['full']))
        rows.append(dict(name=f'{s.capitalize()}  {i:03d}', pair=pair, tags=tags))
    return dict(rows=rows, shapes=shapes, cell=1000*CELL, versions=['V46', 'V64'], label=' · Clearance policy')


def viewer(root, study):
    html = page(payload(root, study))
    html = html.replace('Franka • Paired placements', 'V64 • Contact clearance and final pushes')
    html = html.replace('Where did the push go wrong?', 'How did the final push change the outcome?')
    # Use the common renderer and filter before applying its outcome selector.
    marker = '<label for="group">Show</label>'
    scene = ('<label for="family">Scene</label><select id="family"><option value="">All scenes</option>'
             + ''.join(f'<option>{s.capitalize()}</option>' for s in FAMILIES) + '</select>')
    extra = ('<option value="early">Early probe contact</option>'
             '<option value="changed">V64 changed its probe</option>'
             '<option value="recovered">V64 rescued on push 5</option>'
             '<option value="no_forecast_hit">V64 missed, no predicted hit</option>')
    end = '<option value="neither">Neither passed</option>'
    html = html.replace(marker, scene+marker).replace(end, end+extra)
    html = html.replace('available=rows.filter(',
        "available=rows.filter(r=>r.name.startsWith(el('family').value)).filter(")
    html = html.replace("outcome(r)===group.value", "outcome(r)===group.value||r.tags.includes(group.value)")
    # Include the complete extent of long, rotating footprints.
    pad = ("const pad=Math.max(...shape.flat().map(p=>Math.hypot(...p)))+dataset.cell/Math.sqrt(2)+5;")
    html = html.replace('const bounds=', pad+'const bounds=').replace('-63,', '-pad,').replace('+63]', '+pad]')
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
