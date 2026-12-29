"""Descent-only stress test. Vary the commanded X around a single archived approach.

Every offset runs to the end of descent in the simulator, even if the rule would
have vetoed it. This probes local sensitivity and does not score the controller.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from guard_lab.release import tilt
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from unified_lab.vision import estimate
from . import checkpoint, planner, robot, sweep
from .shadow import confusion

ROOT = robot.ROOT / 'boundary'
OFFSETS = tuple(range(-6, 15))


def source():
    _, z = checkpoint.source('high', 1)
    return z['state'][z['ticks'][3]], z['goal'], z['actions'][3, :2]


def gaps(obs, layout, xy):
    ideal = np.array([[np.r_[xy, .2], np.r_[xy, .116]]])
    vertical = 1000.*sweep.gaps(ideal, obs, layout).min()
    tracked = sweep.assess([xy], sweep.load(), obs, layout).min()
    return dict(vertical_mm=float(vertical), swept_mm=float(tracked))


def run(args):
    from object_lab.arm import PropertyBench
    from pose_lab.arm import Trace, PARK
    from pose_lab.geometry import FLOOR, HEIGHT
    if (args.studio or args.count or args.renders != 6 or digest(args.model) != digest(robot.MODEL)
            or args.split != 'high'):
        raise ValueError('Use the full historical scan and six renders')
    initial, goal, start = source()
    props = robot.v124.protocol('paired')[2]('high')[1][2]
    layout = robot.v124.arm_layout('high')
    scan = np.zeros((3, 7))
    scan[:, 0] = [.385, .52, .655]
    scan[:, 2] = FLOOR+HEIGHT/2+.0001
    scan[:, 6] = 1.
    bench = PropertyBench(args.out, 6, scan, layout, props, False)
    meta = dict(independent=False, source='V124 High 001', push=4,
                scan=bench.calibrate(scan), records=[])
    for i, offset in enumerate(OFFSETS):
        props_read = bench.configure(initial[:, :7], goal, props)
        checkpoint.restore(bench, initial)
        trace = Trace(bench, False)
        obs = trace.measure()
        xy = start + np.array([offset/1000., 0.])
        predicted = gaps(obs, bench.inferred, xy)
        trace.glide(np.r_[xy, PARK[2]], .55, 'approach')
        trace.glide(np.r_[xy, FLOOR+HEIGHT/2], .30, 'descend')
        path = args.out / f'scan-{i:02d}.npz'
        trace.save(path, initial[:, :7], goal)
        meta['records'].append(dict(offset=offset, xy=xy.tolist(), sha256=digest(path),
                                    properties=props_read, predicted=predicted))
        print('Simulated approach', offset, 'mm', flush=True)
    save(args.out / 'manifest.json', meta)


def measure(z, initial):
    if (int(z['hz']) != 240 or z['actions'].size or z['state'].shape != (253, 3, 13)
            or z['paddle'].shape != (252, 3) or not np.isfinite(z['paddle']).all()
            or (z['paddle'] < 0.).any() or not np.array_equal(z['phase'], np.repeat([0, 1], [156, 96]))):
        raise ValueError('Expected an approach and a descent only')
    np.testing.assert_allclose(z['state'][0], initial, atol=1.e-5, rtol=0.)
    motion = z['state'][157:].astype(float)
    drift = 1000.*np.linalg.norm(motion[:, 1:, :2] - initial[1:, :2], axis=-1)
    impulses = z['paddle'][156:]
    hits = np.flatnonzero(impulses.max(1) > 1.e-7)
    return dict(contact=bool(len(hits)), tick=int(hits[0])+1 if len(hits) else None,
                hand_Ns=float(impulses.sum(dtype=float)),
                overhead_Ns=float(z['paddle'][:156].sum(dtype=float)),
                tilt_deg=float(tilt(motion[:, :, 3:7]).max()), drift_mm=float(drift.max()))


def audit(root=ROOT, publish=False):
    from unified_lab.arm_score import _scan
    meta = read(root / 'manifest.json')
    if (meta['independent'] or meta['source'] != 'V124 High 001' or meta['push'] != 4
            or tuple(r['offset'] for r in meta['records']) != OFFSETS
            or (root / 'complete.txt').read_text().strip() != 'OK'):
        raise ValueError('Wrong source or incomplete scan')
    K, T, layout = _scan(root / 'scan.npz', meta['scan'])
    initial, goal, start = source()
    rows = []
    for i, rec in enumerate(meta['records']):
        path = root / f'scan-{i:02d}.npz'
        if digest(path) != rec['sha256']:
            raise ValueError('Damaged approach trace')
        xy = start + np.array([OFFSETS[i]/1000., 0.])
        np.testing.assert_allclose(rec['xy'], xy, rtol=0., atol=1.e-10)
        with np.load(path, allow_pickle=False) as f:
            z = dict(f)
        np.testing.assert_array_equal(z['K'], K)
        np.testing.assert_array_equal(z['T'], T)
        np.testing.assert_array_equal(z['goal'], goal)
        obs = estimate(z['rgb'][0], z['depth'][0], K, T, layout, tabletop=True)
        np.testing.assert_allclose(z['observed'][0], obs, atol=1.e-6)
        prediction = gaps(obs, layout, xy)
        compare(prediction, rec['predicted'], 'Pre-descent forecast')
        rows.append(dict(offset=OFFSETS[i], **prediction, **measure(z, initial)))
    hits = [r['contact'] for r in rows]
    def rule(key, limit):
        return confusion([r[key] < limit for r in rows], hits)
    summary = dict(contacts=sum(hits), tilts=sum(r['tilt_deg'] >= 45. for r in rows),
                   breaches=sum(r['drift_mm'] > 20. for r in rows),
                   vertical=rule('vertical_mm', planner.PREDICTED_MIN),
                   swept=rule('swept_mm', planner.PREDICTED_MIN),
                   overlap=rule('swept_mm', 0.))
    result = dict(summary=summary, rows=rows, source=digest(root / 'manifest.json'),
                  independent=False, margin_mm=planner.PREDICTED_MIN)
    dest = root / 'audit.json'
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest, result)
    else:
        compare(result, read(dest), 'Descent sensitivity')
    print(summary)
    return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=ROOT)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
