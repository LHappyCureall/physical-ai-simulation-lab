"""Rebuild V48 and V46 decisions from measured images and scalar hand impulses."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from passage_lab import replay as common
from . import planner, score, servo
from .robot import BLOCKS, protocol

recordings = partial(common.recordings, controller=planner, select=servo.select)
replay = partial(common.replay, controller=planner, select=servo.select, scoring=score, schedule=protocol)

if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--block', choices=list(BLOCKS))
    cli.add_argument('--split', choices=('low','high'))
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    n, f = replay(args.root, args.block, args.split, args.workers)
    print(f'Replayed {n} decisions and {f} visual updates')
