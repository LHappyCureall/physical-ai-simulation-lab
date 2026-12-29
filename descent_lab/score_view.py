"""Local, dependency-free browser for the paired experiments and interrupted approaches."""
from pathlib import Path
import json

import numpy as np

from guard_lab.release import tilt
from object_lab.observations import digest
from pose_lab.audit import read


def trial(stem, row):
    """Keep event times as well as regular subsamples for the chart. Metrics use every tick."""
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        xy, q, tcp = z['state'][..., :2].astype(float), z['state'][..., 3:7].astype(float), z['tcp']
        drift = 1000.*np.linalg.norm(xy[:, 1:] - xy[0, 1:], axis=-1).max(1)
        phase = z['phase']
    if abs(row['peak_mm']-drift.max()) > 1.e-8 or row['physics_ticks'] != len(phase):
        raise ValueError('Display trace differs from score')
    angle = tilt(q).max(1)
    searches = {s['stroke']: s for s in row['searches']}
    steps = []
    for i, ms in enumerate(row['planning_ms']):
        s = searches.get(i, {})
        d = s.get('descent128')
        detail = []
        if d:
            for f in d['checks']:
                gap = min(g-l for g, l in zip(f['gap_mm'], f['limits_mm'], strict=True))
                outcome = 'withdraw' if f['retreat'] else 'continue'
                detail.append(f"Tick {f['tick']} · {sum(f['visible'])}/3 poses · "
                              f"margin {gap:+.2f} mm · {outcome}")
        item = dict(ms=round(ms, 2), detail=detail)
        if i >= len(row['strokes']) and not row['abort']:
            item.update(action='Stopped before motion', reason=row['stop_reason'])
        else:
            abort = i >= len(row['strokes'])
            p = row['abort'] if abort else row['strokes'][i]
            lo, hi = p['start'], p['end']
            samples = set(range(lo, hi+1, 8)) | {lo, hi}
            for a in (drift, angle):
                samples.add(lo+int(np.argmax(a[lo:hi+1])))
            switches = np.flatnonzero(np.diff(phase[lo:hi]))+lo+1
            samples.update(map(int, switches))
            checks = [f for f in row['preflight'] if f['stroke'] == i]
            samples.update(f['tick'] for f in checks)
            if p['first_breach_tick'] is not None:
                samples.add(p['first_breach_tick'])
            t = sorted(samples)
            changes = list(map(int, [lo, *switches, hi]))
            descents = [[a, b] for a, b in zip(changes, changes[1:]) if phase[a] == 1]
            label = 'Retreated and stopped' if abort else ('Probe' if not i else 'Executed push')
            if not abort and len(checks) > 1:
                label = 'Retreated, then pushed'
            if not abort and i:
                label += ' · '+('target', 'red', 'green')[s['body']]
            item.update(action=label, start=lo, end=hi, t=t, phases=descents,
                        marks=[[f['tick'], f['retreat']] for f in checks],
                        drift=drift[t].round(4).tolist(), angle=angle[t].round(3).tolist(),
                        height=(1000.*tcp[t, 2]).round(3).tolist(), miss=p['miss_mm'],
                        peak=p['cumulative_peak_mm'])
        steps.append(item)
    return dict(ok=row['success'], miss=row['final_mm'], peak=row['peak_mm'], steps=steps)


def viewer(root, study):
    hashes = read(root/'scores/sources.json')
    items = []
    for case in study['cases']:
        group, i = case['split'], case['case']
        pair = []
        for mode in ('v124', 'full'):
            stem = root/'paired'/group/f'{mode}-{i:03d}'
            src = stem.with_suffix('.npz')
            if digest(src) != hashes[src.relative_to(root).as_posix()]:
                raise ValueError('Trace changed after scoring')
            pair.append(trial(stem, case[mode]))
        arm = case['full']
        flags = {'V128 gained': arm['success'] and not case['v124']['success'],
                 'V128 lost': case['v124']['success'] and not arm['success'],
                 'V128 drift breach': bool(arm['crossing']),
                 'V128 tilt ≥45°': bool(arm['tip']['first']),
                 'V128 retreat': any(f['retreat'] for f in arm['preflight']),
                 'V128 approach stopped': bool(arm['abort']),
                 'V128 replan executed': any(f['retreat'] and f['stroke'] < len(arm['strokes'])
                                             for f in arm['preflight']),
                 'V128 missing pose': any(f['valid_poses'] < 3 for f in arm['preflight'])}
        items.append(dict(name=f'{group.capitalize()} {i:03d}', pair=pair,
                          flags=[k for k, v in flags.items() if v]))
    data = json.dumps(items, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_name('score_view.html').read_text(encoding='utf8')
    (root/'inspect.html').write_text(template.replace('/*TRIALS*/[]', data), encoding='utf8', newline='\n')
