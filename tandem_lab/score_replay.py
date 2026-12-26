"""Rebuild V100 decisions from recorded RGB-D and hand impulses."""
from argparse import ArgumentParser
from pathlib import Path

from cycle_lab import score_replay as cycle
from . import robot
from .score_protocol import DESIGN, FAMILIES, verify_schedule


def jobs(root, block=None, split=None, case=None, mode=None):
    yield from cycle.jobs(root, block, split, case, mode, bench=robot, schedule=verify_schedule)


def replay(root, *, publish=False, workers=1, **selection):
    if publish and selection.get('block') is not None:
        raise ValueError('Cannot publish a subset')
    from . import planner
    return cycle.replay(root, publish=publish, workers=workers, bench=robot, design=DESIGN,
                        controller=planner, get_jobs=jobs, **selection)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--block', choices=DESIGN)
    parser.add_argument('--split', choices=FAMILIES)
    parser.add_argument('--case', type=int)
    parser.add_argument('--mode')
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    print(replay(**vars(parser.parse_args())))
