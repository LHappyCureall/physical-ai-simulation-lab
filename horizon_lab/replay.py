"""Recompute each V40 decision before reading that action's next RGB-D frame."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from pose_lab.audit import read
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import planner, score
from .robot import BLOCKS, MODEL, budget, protocol
from sequence_lab.replay import check as check_values


def check(actual, logged, label):
    # Different depths contribute variable-length dictionaries to one beam.
    if isinstance(actual, dict):
        if not isinstance(logged, dict) or actual.keys() != logged.keys():
            raise ValueError(f'Changed keys at {label}')
        for key in actual:
            check(actual[key], logged[key], label+'.'+key)
    elif isinstance(actual, list) and actual and isinstance(actual[0], dict):
        if len(actual) != len(logged):
            raise ValueError(f'Changed depth or shortlist size at {label}')
        for i, (x, y) in enumerate(zip(actual, logged)):
            check(x, y, f'{label}[{i}]')
    else:
        check_values(actual, logged, label)


def episode(src, stem, models, scan, limit):
    log = read(src/(stem+'.json'))
    K, T, layout = scan
    mode, history, poses = log['mode'], [], []
    with np.load(src/(stem+'.npz'), allow_pickle=False) as z:
        rgb, depth, paddle, ticks, goal = (z[k] for k in ('rgb', 'depth', 'paddle', 'ticks', 'goal'))
        for i in range(limit+1):
            poses.append(estimate(rgb[i], depth[i], K, T, layout, tabletop=True))
            if i:
                impulse = float(paddle[ticks[i-1]:ticks[i]].sum(dtype=np.float64))
                history.append((poses[-2], command, poses[-1], impulse))
            if i == limit or not np.isfinite(poses[-1]).all():
                break
            result = planner.plan(poses[-1], goal, limit-i, models, layout, mode, list(history))
            recorded = dict(log['plans'][i])
            recorded.pop('planning_ms')  # Replay cannot reproduce the original wall clock.
            check(result, recorded, f'{stem}[{i}]')
            if not result['commands']:
                break
            command = np.array(result['commands'][0])
        np.testing.assert_allclose(poses, z['observed'], atol=1.e-6, rtol=0.)
        np.testing.assert_allclose(np.array([h[1] for h in history]).reshape(-1, 5),
                                   z['actions'], atol=1.e-7, rtol=0.)
    return len(log['plans'])


def replay(root, *, block_name=None, part=None):
    if block_name is None:
        score.audit(root)
    models = planner.load_models(MODEL)
    total = 0
    try:
        for block in ([block_name] if block_name else BLOCKS):
            for split in ([part] if part else ('low', 'high')):
                if block_name:
                    score.evaluate(root/block/split, block, split)
                src = root/block/split
                manifest = read(src/'manifest.json')
                scan = _scan(src/'scan.npz', manifest['scan_sha256'])
                if 'engine' not in models[2]:
                    from fidelity_lab.native import Verifier
                    from reach_lab.robot import V33_WEIGHTS
                    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=2)
                modes, _, layouts = protocol(block)
                for i in range(len(layouts(split))):
                    for mode in modes:
                        total += episode(src, f'{mode}-{i:03d}', models, scan, budget(block))
                print(f'{block}/{split} verified', flush=True)
    finally:
        if 'engine' in models[2]:
            models[2]['engine'].close()
    return total


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--block', choices=[*BLOCKS, 'reserve'])
    cli.add_argument('--split', choices=('low', 'high'))
    args = cli.parse_args()
    if args.split and not args.block:
        cli.error('--split requires --block')
    count = replay(args.root, block_name=args.block, part=args.split)
    print(f'Replayed {count} decisions from sensor data')
