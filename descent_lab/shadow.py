"""Post-hoc audit of the frozen descent rules on V124 actions that actually ran.

Only the independent panel's V124 arm supplies labels here. A veto does not
erase its own outcome. We do not impute a return for a different command.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from guard_lab.release import tilt
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import incident, planner, robot, sweep


def outcomes(phase, paddle, orientation):
    if (len(phase) < 253 or paddle.shape != (len(phase), 3)
            or orientation.shape != (len(phase)+1, 3, 4)
            or not (phase[:156] == 0).all() or not (phase[156:252] == 1).all()
            or phase[252] != 2 or (phase[252:] == 1).any()):
        raise ValueError('Expected the V124 stroke clock without retreats')
    if not np.isfinite(paddle).all() or np.any(paddle < 0):
        raise ValueError('Invalid hand impulse')
    pulse = np.flatnonzero(paddle[156:252].max(axis=1) > 1.e-7)
    angle = tilt(orientation.astype(float))
    return dict(contact=bool(len(pulse)), offset=int(pulse[0])+1 if len(pulse) else None,
                peak_deg=float(angle[1:].max()), initial_deg=float(angle[0].max()))


def confusion(predicted, measured):
    if len(predicted) != len(measured):
        raise ValueError('Unequal populations')
    tp = fp = fn = tn = 0
    for alert, event in zip(predicted, measured):
        if alert:
            if event:
                tp += 1
            else:
                fp += 1
        elif event:
            fn += 1
        else:
            tn += 1
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, sensitivity=tp/(tp+fn) if tp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None)


def summarize(rows):
    hits = [r['contact'] for r in rows]
    tips = [r['peak_deg'] >= 45. for r in rows]
    plain = [r['vertical_mm'] < planner.PREDICTED_MIN for r in rows]
    gaps = [r['swept_mm'] < planner.PREDICTED_MIN for r in rows]
    warnings = [r['p45'] >= planner.MAX_TIP for r in rows]
    combined = [g or t for g, t in zip(gaps, warnings)]
    events = [c or t for c, t in zip(hits, tips)]
    return dict(actions=len(rows), contacts=sum(hits), tilts=sum(tips),
                layouts=len({(r['split'], r['case']) for r in rows}),
                already_tilted=sum(r['initial_deg'] >= 45. for r in rows),
                vertical=confusion(plain, hits), swept=confusion(gaps, hits),
                tilt=confusion(warnings, tips), either=confusion(combined, events))


def trial(folder, split, i, layout, cache):
    stem = folder / f'v124-{i:03d}'
    record = read(stem.with_suffix('.json'))
    if (record['split'], record['case'], record['mode']) != (split, i, 'v124'):
        raise ValueError('Unexpected trial')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as src:
        z = {k:src[k] for k in ('observed', 'actions', 'goal', 'ticks', 'phase', 'paddle', 'state')}
    if len(z['ticks']) != len(z['actions']) + 1 or z['ticks'][-1] != len(z['phase']):
        raise ValueError('Incomplete trial')
    rows = []
    for j in range(1, len(z['actions'])):
        p = record['plans'][j]
        idx = p['horizon']['selected']
        candidate = p['horizon']['finalists'][idx]
        if not candidate['feasible'] or 'descent128' in p:
            raise ValueError('Expected an executed baseline proposal')
        np.testing.assert_allclose(candidate['commands'][0], z['actions'][j], atol=1.e-7, rtol=0.)
        obs = z['observed'][j]
        before = incident.history(record, z, j)
        forecast = incident.review(p, obs, layout, z['goal'], cache, before)[idx]
        xy = z['actions'][j, :2]
        vertical = np.array([np.r_[xy, .2], np.r_[xy, .116]])
        gap = 1000.*sweep.gaps(vertical[None], obs, layout).min()
        # Open the measured segment only after the forecast has been computed.
        lo, hi = z['ticks'][j:j+2]
        measured = outcomes(z['phase'][lo:hi], z['paddle'][lo:hi], z['state'][lo:hi+1, :, 3:7])
        rows.append(dict(split=split, case=i, push=j+1, vertical_mm=float(gap),
                         swept_mm=min(forecast['gap_mm']), p45=forecast['p45'], **measured))
    return rows


def audit(root=robot.ROOT, publish=False):
    modes, splits, _ = robot.protocol('paired')
    if modes != ('v124', 'full'):
        raise ValueError('Unexpected comparison')
    cache, rows, sources = incident.weights(), [], {}
    for split, (_, n, *_) in splits.items():
        folder = root / 'paired' / split
        roster = read(folder / 'manifest.json')['recordings']
        if (folder / 'complete.txt').read_text().strip() != 'OK' or set(roster) != {
                f'{m}-{i:03d}' for i in range(n) for m in modes}:
            raise ValueError('Incomplete paired panel')
        scan = folder / 'scan.npz'
        with np.load(scan, allow_pickle=False) as z:
            layout = [z[f'cells_{b}'] for b in range(3)]
        for path in [scan, *sorted(folder.glob('v124-*.*'))]:
            if path.suffix in ('.npz', '.json'):
                sources[path.relative_to(root).as_posix()] = digest(path)
        for i in range(n):
            rows.extend(trial(folder, split, i, layout, cache))
    result = dict(summary=summarize(rows), rows=rows, sources=sources,
                  margin_mm=planner.PREDICTED_MIN, veto=planner.MAX_TIP)
    dest = root / 'shadow.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest, result)
    else:
        compare(result, read(dest), 'Baseline risk replay')
    print(result['summary'])
    return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=robot.ROOT)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
