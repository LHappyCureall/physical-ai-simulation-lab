"""Attribute the first displacement violation in a paired episode to a physics step."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from object_lab.score import save
from pose_lab.audit import compare, read
from . import robot
from .score_protocol import roster, verify_cases

PHASE = ('approach', 'descend', 'push', 'lift', 'park', 'settle')


def trace(state, ticks, phase, commands, plans):
    """States are after ticks. The producing command and phase live one index earlier."""
    xy = np.asarray(state[:, 1:, :2], float)
    if (not np.isfinite(xy).all() or not len(ticks) or ticks[0] != 0 or ticks[-1] != len(xy)-1
            or not (np.diff(ticks) > 0).all() or len(phase) != len(xy)-1 or len(commands) != len(phase)):
        raise ValueError('Incomplete reset or physics data')
    distance = np.linalg.norm(xy-xy[0], axis=-1)*1000.
    peaks = distance.max(1)
    exposed = []
    for k, (a, b) in enumerate(zip(ticks[:-1], ticks[1:])):
        if not np.all(commands[a:b] == k):
            raise ValueError('Command clock mismatch')
        h = plans[k].get('horizon')
        forecast = None
        if h is not None:
            chosen = h['finalists'][h['selected']]
            forecast = float(np.asarray(chosen['raw_peaks_mm'])[:, 0].max())
            if not 0. <= forecast <= 20.+1.e-8 or not chosen['feasible']:
                raise ValueError('Unexpected accepted peak')
        high = float(peaks[a:b+1].max())
        row = dict(push=k+1, forecast_mm=forecast, peak_mm=high, start_mm=float(peaks[a]),
                   route=h['route'] if h else 'probe', crossed=high > 20.)
        exposed.append(row)
        if high > 20.:
            t = int(a+1+np.flatnonzero(peaks[a+1:b+1] > 20.)[0])
            driver = int(phase[t-1])
            if not 0 <= driver < len(PHASE):
                raise ValueError('Unknown physical phase')
            row.update(tick=t, phase=PHASE[driver], body=int(distance[t].argmax())+1,
                       overshoot_mm=high-20.)
            break
    return exposed


def summarize(episodes):
    exposed = [r for arm in episodes for r in arm]
    events = [r for r in exposed if r['crossed']]
    selected = [r for r in exposed if r['forecast_mm'] is not None]
    by_push = [dict(at_risk=sum(r['push']==k for r in exposed),
                    first=sum(r['push']==k for r in events)) for k in range(1,6)]
    return dict(breaches=len(events), by_push=by_push, phases=dict(Counter(r['phase'] for r in events)),
                routes=dict(Counter(r['route'] for r in events)),
                screened=len(selected), forecast_under_10=sum(r['forecast_mm'] < 10. for r in selected),
                failed_under_10=sum(r['forecast_mm'] < 10. and r['crossed'] for r in selected),
                forecast_under_15=sum(r['forecast_mm'] < 15. for r in selected),
                failed_under_15=sum(r['forecast_mm'] < 15. and r['crossed'] for r in selected))


def episode(folder, i, mode):
    stem = folder/f'{mode}-{i:03d}'
    plans = read(stem.with_suffix('.json'))['plans']
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        return trace(z['state'], z['ticks'], z['phase'], z['command_id'], plans)


def outcome(folder, i, mode, arm, score):
    """Separate early planner stops from exhausted budgets in the no-breach failures."""
    log = read(folder/f'{mode}-{i:03d}.json')
    if arm and arm[-1]['crossed']:
        return 'breach'
    if score['success']:
        return 'pass'
    if log['status'] == 'planner stop' and len(arm) < robot.BUDGET:
        return 'clean_stop'
    if log['status'] == 'budget' and len(arm) == robot.BUDGET:
        return 'clean_budget'
    raise ValueError('Unexpected termination without a placement or breach')


def audit(root, publish=False):
    result = root/'crossing.json'
    if publish and result.exists():
        raise FileExistsError(result)
    study = read(root/'scores/paired.json')
    verify_cases(study, 'paired')
    for s in robot.FAMILIES:
        if tuple(read(root/'paired'/s/'manifest.json')['phases']) != PHASE:
            raise ValueError('Unrecognized phase dictionary')
    records = []
    modes = robot.BLOCKS['paired'][2]
    for (s,i), case in zip(roster('paired'), study['cases'], strict=True):
        row = dict(split=s, case=i, outcomes={})
        for mode in modes:
            arm = episode(root/'paired'/s, i, mode)
            row[mode] = arm
            row['outcomes'][mode] = outcome(root/'paired'/s, i, mode, arm, case[mode])
            if next((r['tick'] for r in arm if r['crossed']), None) != case[mode]['first_breach_tick']:
                raise ValueError('First crossing disagrees with the primary audit')
        records.append(row)
    summary = {m:summarize([r[m] for r in records]) for m in modes}
    for mode in modes:
        summary[mode]['outcomes'] = dict(Counter(r['outcomes'][mode] for r in records))
        if summary[mode]['breaches'] != study[mode]['breaches']:
            raise ValueError('Mismatch with main trial counts')
    report = dict(summary=summary, cases=records)
    if publish:
        save(result, report)
    else:
        compare(report, read(result), 'First threshold crossings')
    print(summary)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=robot.ROOT)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
