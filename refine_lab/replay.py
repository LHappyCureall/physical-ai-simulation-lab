"""Reconstruct V42 decisions and visual servo requests from captured sensors."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from fidelity_lab.native import Verifier
from horizon_lab.replay import check
from pose_lab.audit import read
from reach_lab.robot import V33_WEIGHTS
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import planner, score, servo
from .robot import BLOCKS, BUDGET, MODEL, protocol


def feedback(z, scan, i, command, poses, predicted, offset, *, policy=servo):
    """Rebuild the visual input and requested XY offset before each subsequent setpoint."""
    first = int(z['ticks'][i])
    begin = first+int(np.flatnonzero(z['phase'][first:] == 2)[0])
    desired = np.zeros(2)
    for k in policy.schedule(command):
        if z['servo_ticks'][offset] != begin+k:
            raise ValueError('Visual update occurred at an unexpected tick')
        pose = estimate(z['servo_rgb'][offset], z['servo_depth'][offset], *scan, tabletop=True)
        desired = policy.feedback(pose, poses[-1], poses[0], z['goal'], command, predicted, k, desired)
        np.testing.assert_allclose(pose, z['servo_pose'][offset], atol=1.e-6, rtol=0., equal_nan=True)
        np.testing.assert_allclose(desired, z['servo_delta'][offset], atol=1.e-8, rtol=0.)
        offset += 1
    return offset


def episode(src, stem, models, scan, *, controller=planner, select_servo=None):
    log = read(src/(stem+'.json'))
    mode, history, poses = log['mode'], [], []
    with np.load(src/(stem+'.npz'), allow_pickle=False) as archive:
        z = {k: archive[k] for k in ('ticks', 'goal', 'paddle', 'rgb', 'depth', 'actions',
             'observed', 'phase', 'servo_ticks', 'servo_rgb', 'servo_depth', 'servo_pose', 'servo_delta')}
    offset = count = 0
    for i in range(BUDGET+1):
        poses.append(estimate(z['rgb'][i], z['depth'][i], *scan, tabletop=True))
        if i:
            lo, hi = z['ticks'][i-1:i+1]
            impulse = float(z['paddle'][lo:hi].sum(dtype=np.float64))
            history.append((poses[-2], command, poses[-1], impulse))
        if i == BUDGET or not np.isfinite(poses[-1]).all():
            break
        result = controller.plan(poses[-1], z['goal'], BUDGET-i, models, scan[2], mode, list(history))
        recorded = dict(log['plans'][i])
        recorded.pop('planning_ms')
        check(result, recorded, f'{stem}[{i}]')
        count += 1
        if not result['commands']:
            break
        command = np.array(result['commands'][0])
        policy = (select_servo(mode, i, result) if select_servo is not None else
                  servo if servo.enabled(mode, i, result) else None)
        if policy is not None:
            predicted = np.asarray(result['predicted'][0])
            offset = feedback(z, scan, i, command, poses, predicted, offset, policy=policy)
    if offset != len(z['servo_ticks']) or count != len(log['plans']):
        raise ValueError('Unexpected controller or feedback records')
    np.testing.assert_allclose(poses, z['observed'], atol=1.e-6, rtol=0., equal_nan=True)
    np.testing.assert_allclose(np.array([r[1] for r in history]).reshape(-1, 5),
                               z['actions'], atol=1.e-7, rtol=0.)
    return count, offset


def replay(root, block_name=None, split_name=None, workers=3):
    if split_name and not block_name:
        raise ValueError('Choose a block before selecting a split')
    if not block_name:
        score.audit(root)
    models = planner.load_models(MODEL)
    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    total = np.zeros(2, dtype=int)
    try:
        for block in ([block_name] if block_name else BLOCKS):
            for split in ([split_name] if split_name else ('low', 'high')):
                src = root/block/split
                if block_name:
                    score.evaluate(src, block, split)
                scan = _scan(src/'scan.npz', read(src/'manifest.json')['scan_sha256'])
                modes, _, layouts = protocol(block)
                for i in range(len(layouts(split))):
                    for mode in modes:
                        total += episode(src, f'{mode}-{i:03d}', models, scan)
                print(f'{block}/{split} verified', flush=True)
    finally:
        models[2]['engine'].close()
    return total.tolist()


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--block', choices=list(BLOCKS))
    cli.add_argument('--split', choices=('low', 'high'))
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    n, f = replay(args.root, args.block, args.split, args.workers)
    print(f'Replayed {n} plans and {f} visual feedback updates')
