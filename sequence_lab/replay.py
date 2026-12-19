"""Recompute each V38 decision before reading that action's next RGB-D frame."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from pose_lab.audit import read
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import planner, score
from .robot import BLOCKS, MODEL, budget, protocol


def check(actual, logged, name='decision'):
    if isinstance(actual, dict):
        if not isinstance(logged, dict) or set(logged) != set(actual):
            raise ValueError(f'Changed fields at {name}')
        for key, value in actual.items():
            check(value, logged[key], f'{name}.{key}')
    elif isinstance(actual, (float, list)):
        a, b = np.asarray(actual), np.asarray(logged)
        if a.dtype.kind in 'if':
            np.testing.assert_allclose(a, b, atol=1.e-7, rtol=1.e-5, equal_nan=False, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)
    elif actual != logged:
        raise ValueError(f'Changed {name}')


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


def replay(root):
    score.audit(root)
    models = planner.load_models(MODEL)
    total = 0
    try:
        for block in BLOCKS:
            for split in ('low', 'high'):
                src = root/block/split
                manifest = read(src/'manifest.json')
                scan = _scan(src/'scan.npz', manifest['scan_sha256'])
                if 'engine' not in models[2]:
                    planner.warmup(models, scan[2], gpu=False)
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
    print(f'Replayed {replay(cli.parse_args().root)} decisions from sensor data')
