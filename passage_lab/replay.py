"""Regenerate every V46 search tree, stroke and feedback request from the measured RGB-D frames."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from fidelity_lab.native import Verifier
from pose_lab.audit import read
from reach_lab.robot import V33_WEIGHTS
from refine_lab.replay import episode
from unified_lab.arm_score import _scan
from . import planner, score, servo
from .robot import BLOCKS, protocol


def recordings(src, models, scan, modes, indices, *, controller=planner, select=servo.select):
    total = np.zeros(2, dtype=int)
    for i in indices:
        for mode in modes:
            total += episode(src, f'{mode}-{i:03d}', models, scan, controller=controller,
                             select_servo=select)
    return total


def replay(root, block_name=None, split_name=None, workers=3, *, controller=planner,
           scoring=score, schedule=protocol, select=servo.select):
    if split_name and not block_name:
        raise ValueError('Choose a block before selecting a split')
    if not block_name:
        scoring.audit(root)
    models = controller.load_models()
    models[2]['engine'] = Verifier(V33_WEIGHTS, workers=workers)
    total = np.zeros(2, dtype=int)
    try:
        for block in ([block_name] if block_name else BLOCKS):
            modes, _, layouts = schedule(block)
            for split in ([split_name] if split_name else ('low', 'high')):
                src = root/block/split
                if block_name:
                    scoring.evaluate(src, block, split)
                scan = _scan(src/'scan.npz', read(src/'manifest.json')['scan_sha256'])
                subtotal = recordings(src, models, scan, modes, range(len(layouts(split))),
                                      controller=controller, select=select)
                print(f'{block}/{split} verified {subtotal[0]} decisions, {subtotal[1]} updates',
                      flush=True)
                total += subtotal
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
    print(f'Replayed {n} decisions and {f} visual updates')
