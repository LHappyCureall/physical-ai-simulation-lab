"""Export a V72 research figure and a standalone player for the recorded pairs."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt

from object_lab.observations import digest
import numpy as np
from matplotlib.ticker import PercentFormatter
from passage_lab.figure import _outcomes
from passage_lab.inspect_pairs import track, page
from pose_lab.audit import read
from pose_lab.geometry import CELL
from refine_lab.figure import BLUE, EDGE, LEFT, MID, RIGHT
from tools.pose_figure import GREEN, INK, PAPER, RUST, SOFT, _axes, _label, _line

from . import robot
from .score_protocol import BASELINE, CONTROLS, DESIGN, FAMILIES, IMPULSE_NS, finish, verify_cases
from .score_report import check

POLICIES = (('v46', 'V46', BLUE), ('full', 'V72', GREEN))
NAMES = ('No library', 'No world update', 'No V71 costs', 'Seed model', 'V72 full')


def checked(study, block):
    verify_cases(study, block)
    for mode in DESIGN[block][2]:
        check([r[mode] for r in study['cases']], study[mode])
    return study['cases']


def _families(fig, study, policies=POLICIES, *, fifth_label='Rescued'):
    _label(fig, MID, .758, 'B    The final two pushes', 16, bold=True)
    _label(fig, RIGHT, .758, '27 layouts per family', 11.6, SOFT, align='right')
    columns = (.69, .766, .843, .925)
    for x, title in zip(columns, ('Push 4', 'Pending', fifth_label, 'Final')):
        _label(fig, x, .707, title, 11.4, SOFT, align='center')
    offset = .008*max(0,len(policies[0][1])-3)
    _label(fig, MID, .707, policies[0][1], 11.4, BLUE, True)
    _label(fig, MID+.034+offset, .707, '/', 11.4, SOFT)
    _label(fig, MID+.047+offset, .707, policies[1][1], 11.4, GREEN, True)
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
        for (mode, _, color), align, sign in zip(policies, ('right', 'left'), (-1, 1)):
            stats = info[mode]
            values = [stats['terminal']['through_four'], stats['terminal']['pending'],
                      stats['terminal']['recovered'], stats['successes']]
            for x, count in zip(columns, values):
                _label(fig, x+.007*sign, y, str(count), 11.8, color, total, align)
    _label(fig, MID, .479, 'Pending means outside the goal after push four with no breach.', 10.7, SOFT)


def _controls(fig, study, controls=CONTROLS, names=NAMES):
    _label(fig, LEFT, .398, 'C    Ablations', 16, bold=True)
    _label(fig, EDGE, .398, f"{study['layouts']} separate matched layouts", 11.6, SOFT, align='right')
    columns = [.24, .325, .407, .492]
    for x, name in zip(columns, ('Passes', 'Breaches', 'Calls', 'P95 ms')):
        _label(fig, x, .347, name, 11.2, SOFT, align='right')
    _line(fig, LEFT, .329, EDGE)
    for j, (mode, name) in enumerate(zip(controls, names, strict=True)):
        y, t = .302-.039*j, study[mode]
        if mode == 'full':
            _line(fig, LEFT, y+.020, EDGE)
        style = dict(color=GREEN if mode == 'full' else INK, bold=mode == 'full')
        _label(fig, LEFT, y, name, 11.6, **style)
        last = t['all_calls']
        p95 = f"{last['p95_ms']:.2f}" if last['decisions'] else '—'
        values = (t['successes'], t['breaches'], last['decisions'], p95)
        for x, value in zip(columns, values):
            _label(fig, x, y, str(value), 11.6, align='right', **style)
    _label(fig, LEFT, .093, 'P95 includes every recorded planner call in each arm.', 10.9, SOFT)


def _deadline(fig, rows, primary, policies=POLICIES, *, long_tail=False, limit=100):
    _label(fig, MID, .398, 'D    All planner calls (ms)', 15.6, bold=True)
    _label(fig, RIGHT, .398, f'P95 below {limit} ms', 11.6, RUST, align='right')
    ax = _axes(fig, [.588, .166, .368, .173])
    ax.axhline(.95, ls='--', lw=1., color=SOFT)
    ax.axvline(limit, ls='--', lw=1.5, color=RUST)
    for j, (m, name, color) in enumerate(policies):
        times = np.sort([ms for row in rows for ms in row[m]['planning_ms']])
        if len(times):
            p95 = np.percentile(times, 95)
            np.testing.assert_allclose(p95, primary[m]['all_calls']['p95_ms'])
            ax.step(np.r_[0., times], np.arange(len(times)+1)/len(times), where='post', lw=2.1, color=color)
            ax.scatter([p95], [.95], s=60, ec=PAPER, color=color, zorder=4)
            caption = f'{name}   {len(times)} calls   P95 {p95:.1f} ms'
        else:
            caption = name+'   No calls'
        _label(fig, MID+.215*j, .093, caption, 11.4, color, True)
    ax.set(xlim=(0., max(112., ax.get_xlim()[1])), ylim=(0., 1.05), yticks=[0., .5, .95])
    if long_tail and ax.get_xlim()[1] > 450.:
        maximum = max(primary[m]['all_calls']['max_ms'] for m, _, _ in policies)
        ax.set_xscale('symlog', linthresh=150., linscale=2.5)
        ticks = [i for i in (0, 25, 50, 75, 100, 125, 150, 500, 1500, 4000) if i <= maximum]
        ax.set_xticks(ticks, labels=list(map(str, ticks)))
        ax.set_xlim(0., maximum*1.34)
        ax.text(.975, .14, f'Log scale above 150 ms    •    Max {maximum:,.1f} ms',
                transform=ax.transAxes, ha='right', fontsize=10.8, color=SOFT,
                bbox=dict(facecolor=PAPER, edgecolor='none', pad=2.))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))


def rollout(report, output, *, version='V72'):
    """Separate error accumulation from changes in which trials are still running."""
    fig = plt.figure(figsize=(15, 7), facecolor=PAPER)
    try:
        _label(fig, LEFT, .937, f'PHYSICAL AI SIMULATION LAB   /   {version}', 12, GREEN, True)
        _label(fig, RIGHT, .937, f'108 matched layouts    •    {version} actions only', 12, SOFT, align='right')
        _label(fig, LEFT, .852, 'How fast does orientation error grow without new observations?', 24, bold=True)
        _label(fig, LEFT, .776, 'Mean target orientation error on SO(3). Each window starts from RGB-D and uses the commands Franka received.', 12.1, SOFT)
        _line(fig, LEFT, .73, RIGHT)
        high = max([10.]+[r['rotation_deg'][key+'_ci95'][1] for group in ('all', 'four_steps')
                           for r in report[group].values() if r['windows'] for key in ('before', 'after')])
        for x, group, title in [(LEFT, 'all', 'All available windows'),
                                (MID, 'four_steps', 'Same four-push sequences throughout')]:
            rows = [report[group][str(h)] for h in range(1, 5)]
            _label(fig, x, .666, title, 15.3, bold=True)
            ax = _axes(fig, [x+.038, .245, .369, .365])
            ax.axhline(10., ls='--', lw=1.5, color=RUST)
            for key, color in [('before', BLUE), ('after', GREEN)]:
                y = [r['rotation_deg'][key] if r['windows'] else np.nan for r in rows]
                ci = [r['rotation_deg'][key+'_ci95'] if r['windows'] else [np.nan]*2 for r in rows]
                ax.fill_between(range(1, 5), *np.array(ci).T, color=color, alpha=.13, lw=0)
                ax.plot(range(1, 5), y, 'o-' if key == 'before' else 's-', color=color, lw=2., ms=6.)
            ticks = [f"{j+1} push{'es' if j else ''}\nn = {r['windows']}" for j, r in enumerate(rows)]
            ax.set(xlim=(.8, 4.2), ylim=(0., high*1.10), xticks=range(1, 5), xticklabels=ticks)
            ax.yaxis.set_major_formatter('{x:g}°')
        _label(fig, LEFT, .098, '●   Before world update', 12., BLUE, True)
        _label(fig, LEFT+.219, .098, '■   After world update', 12., GREEN, True)
        _label(fig, LEFT+.445, .098, '4-step target < 10°', 11.5, RUST, True)
        _label(fig, RIGHT, .098, 'Bands show 95% bootstrap intervals', 11.5, SOFT, align='right')
        _label(fig, LEFT, .042, 'The same commands drive both predictions. Later commands came from closed-loop execution and were supplied during replay.', 11., SOFT)
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


def render(primary, ablation, output, *, policies=POLICIES, controls=CONTROLS, names=NAMES, auditor=checked,
           long_tail=False):
    rows = auditor(primary, 'paired')
    auditor(ablation, 'ablate')
    fig = plt.figure(figsize=(16, 10.5), facecolor=PAPER)
    try:
        _label(fig, LEFT, .949, 'PHYSICAL AI SIMULATION LAB     /     '+policies[1][1], 12, GREEN, True)
        _label(fig, RIGHT, .949, 'Isaac Sim    •    Franka Panda    •    RGB-D feedback', 12, SOFT, align='right')
        _label(fig, LEFT, .885, 'World-model planning across 108 matched Franka layouts', 26, bold=True)
        _label(fig, LEFT, .832, 'Four new target shapes. The target must finish within 10 mm. '
               'Both neighbors must stay within 20 mm of reset at every 240 Hz tick.', 12., SOFT)
        _line(fig, LEFT, .799, RIGHT, INK, 1.2)
        _outcomes(fig, rows, primary, policies, .65)
        _families(fig, primary, policies)
        _line(fig, LEFT, .444, RIGHT)
        _controls(fig, ablation, controls, names)
        _deadline(fig, rows, primary, policies, long_tail=long_tail)
        _line(fig, LEFT, .062, RIGHT)
        _label(fig, LEFT, .032, 'Paired intervals resample layouts within scene families.    pp = percentage points.',
               10.4, SOFT)
        _label(fig, RIGHT, .032, 'Timing includes probes and stops. Camera capture and motion are separate.',
               10.4, SOFT, align='right')
        fig.savefig(output, dpi=150, facecolor=PAPER)
    finally:
        plt.close(fig)


def payload(root, study, *, bench=robot, version='V72', modes=BASELINE, verify=verify_cases, limit=100):
    verify(study, 'paired')
    hashes = read(root/'scores/sources.json')
    shapes = {s.capitalize(): [(1000*c).round(3).tolist() for c in bench.arm_layout(s)] for s in FAMILIES}
    rows = []
    for case in study['cases']:
        s, i = case['split'], case['case']
        pair = []
        for mode in modes:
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
                trial['frames'][1]['detail'] = (f"{contact} · {shift}{note}"
                    f" · Opening hand impulse {probe['hand_ns']:.3f} N·s")
            for search in case[mode]['searches']:
                if not search['queue_length']:
                    continue
                frame = trial['frames'][search['stroke']+1]
                line = (f"{search['proposed']} proposals · {search['verified']} reviewed"
                        f" · {search['allowed']} feasible")
                if 'adjustments' in search:
                    line += f" · Estimated chance of a joint pass {search['adjustments']['reach']:.1%}"
                    device = 'GPU' if search['gpu'] else 'CPU'
                    line += f" · {device} screen kept {search['kept']} of {search['screened']}"
                    line += f" · {search['generated']} library candidates"
                    if search['library_selected']:
                        line += " · Selected command matches library"
                    if search['world_changed']:
                        line += " · World cost changed action"
                    degrees = np.degrees(search['adjustments']['yaw_delta'][0])
                    line += f" · Yaw update {degrees:+.1f}°"
                if search['stroke'] == 4:
                    best = case[mode]['after']['4']['best_queue_mm']
                    line += f" · Best predicted error {best:.2f} mm"
                frame['detail'] = line
            pair.append(trial)
        if pair[0]['goal'] != pair[1]['goal']:
            raise ValueError('Different goals in a pair')
        tags = []
        if any(case[m]['probe'].get('any_early') for m in modes):
            tags.append('early')
        if any(case[m]['probe'].get('hand_ns', 0.) > IMPULSE_NS for m in modes):
            tags.append('high')
        if case['full']['probe']['modified']:
            tags.append('changed')
        if any(ms >= limit for ms in case['full']['planning_ms']):
            tags.append('over')
        if any(s.get('world_changed') for s in case['full']['searches']):
            tags.append('world')
        if any(s.get('library_selected') for s in case['full']['searches']):
            tags.append('library')
        tags.append(finish(case['full']))
        rows.append(dict(name=f'{s.capitalize()}  {i:03d}', pair=pair, tags=tags))
    return dict(rows=rows, shapes=shapes, cell=1000*CELL, versions=[modes[0].upper(), version], label=' · World model')


def viewer(root, study, *, data=None, filters=''):
    if data is None:
        data = payload(root, study)
    version = data['versions'][1]
    html = page(data)
    html = html.replace('Franka • Paired placements', version+' • World-model planning')
    html = html.replace('Where did the push go wrong?', 'Which prediction changed the move?')
    # Use the common renderer and filter before applying its outcome selector.
    marker = '<label for="group">Show</label>'
    scene = ('<label for="family">Scene</label><select id="family"><option value="">All scenes</option>'
             + ''.join(f'<option>{s.capitalize()}</option>' for s in FAMILIES) + '</select>')
    extra = ('<option value="early">Early probe contact</option>'
             f'<option value="high">Opening hand impulse &gt; {IMPULSE_NS:g} N·s</option>'
             '<option value="changed">V72 changed its probe</option>'
             '<option value="world">V72 world cost changed the action</option>'
             '<option value="library">V72 command matched library</option>'
             '<option value="over">V72 planner call took ≥100 ms</option>'
             '<option value="recovered">V72 rescued on push 5</option>'
             '<option value="no_forecast_hit">V72 missed, no predicted hit</option>')
    end = '<option value="neither">Neither passed</option>'
    html = html.replace(marker, scene+marker).replace(end, end+extra.replace('V72', version)+filters)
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
    rollout(read(args.root/'rollout.json')['paired']['full'], args.root/'rollout.png')
    print('Wrote franka.png, rollout.png and inspect.html')
