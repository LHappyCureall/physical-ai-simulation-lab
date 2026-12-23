"""Measure V76 conditional XY, SO(3) and yaw forecasts on issued Franka commands."""
from argparse import ArgumentParser
from pathlib import Path

from cycle_lab import score_rollout as cycle
from . import robot
from .score_protocol import DESIGN, verify_cases


def analyze(root, block, mode, study, cache, layouts):
    from . import world
    return cycle.analyze(root, block, mode, study, cache, layouts, correction=world.apply)


def audit(root, publish=False):
    from . import world
    return cycle.audit(root, publish, bench=robot, design=DESIGN, verify=verify_cases, model=world)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
