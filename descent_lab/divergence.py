"""Separate early execution variation from explicit V128 changes to a verified queue."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.score import save
from pose_lab.audit import compare, read
from . import robot


def read_arm(folder, case, mode):
    stem = folder / f'{mode}-{case:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['mode'], log['case'], log['split']) != (mode, case, folder.name):
        raise ValueError('Wrong trial in the pair')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        initial, goal, state = (z[k] for k in ('initial', 'goal', 'state'))
        measured = state[:, :, :2].astype(float)
        end = int(z['ticks'][1])
        exposure = z['observed'][0, :, :2].astype(float)
        cmd = z['actions'][0]
    if 'descent128' in log['plans'][0] or not np.isfinite(exposure).all():
        raise ValueError('Probe or initial exposure is not comparable')
    reviews = [p['descent128'] for p in log['plans'] if 'descent128' in p]
    new_queue = any(d['prior'] != d['selected'] for d in reviews)
    withdrawal = any(f['retreat'] for d in reviews for f in d['checks'])
    miss = float(1000.*np.linalg.norm(measured[-1, 0]-goal))
    peak = float(1000.*np.linalg.norm(measured[:, 1:]-measured[0, 1:], axis=-1).max())
    arm = dict(miss_mm=miss, peak_mm=peak, success=miss <= 10. and peak <= 20.,
               new_queue=new_queue, withdrawal=withdrawal)
    return arm, (initial, goal, measured[0], exposure, cmd, measured[end])


def distance(a, b):
    return float(1000.*np.linalg.norm(a-b, axis=-1).max())


def pair(folder, case):
    old, a = read_arm(folder, case, 'v124')
    new, b = read_arm(folder, case, 'full')
    for x, y in zip(a[:2], b[:2]):
        np.testing.assert_array_equal(x, y)
    return dict(split=folder.name, case=case, v124=old, full=new,
                reset_mm=distance(a[2], b[2]), observation_mm=distance(a[3], b[3]),
                command_mm=distance(a[4][:4].reshape(2, 2), b[4][:4].reshape(2, 2)),
                duration_ms=1000.*float(abs(a[4][4]-b[4][4])), postprobe_mm=distance(a[5], b[5]))


def summarize(rows):
    result = dict(count=len(rows), gained=0, lost=0, lost_target=0, lost_drift=0, lost_both=0)
    for r in rows:
        a, b = r['v124'], r['full']
        if a['success'] and not b['success']:
            result['lost'] += 1
            if b['miss_mm'] > 10. and b['peak_mm'] > 20.:
                result['lost_both'] += 1
            elif b['miss_mm'] > 10.:
                result['lost_target'] += 1
            else:
                result['lost_drift'] += 1
        elif b['success'] and not a['success']:
            result['gained'] += 1
    if rows:
        result['quantiles'] = {k:np.percentile([r[k] for r in rows], [50, 95, 100]).tolist()
                               for k in ('reset_mm', 'observation_mm', 'command_mm',
                                         'duration_ms', 'postprobe_mm')}
    return result


def audit(root=robot.ROOT, publish=False):
    _, splits, _ = robot.protocol('paired')
    rows = [pair(root / 'paired' / s, i) for s, (_, n, *_) in splits.items() for i in range(n)]
    def changed(r):
        return r['full']['new_queue'] or r['full']['withdrawal']
    summary = dict(all=summarize(rows), intervention=summarize([r for r in rows if changed(r)]),
                   same_rank=summarize([r for r in rows if not changed(r)]))
    result = dict(summary=summary, rows=rows)
    path = root / 'divergence.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path, result)
    else:
        compare(result, read(path), 'Paired probe and queue audit')
    print(summary['all'])
    for label in ('intervention', 'same_rank'):
        print(label, {k:v for k,v in summary[label].items() if k != 'quantiles'})
    return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=robot.ROOT)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
