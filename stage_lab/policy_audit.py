"""V76 post-hoc policy comparison on identical corrected paths and staging fees."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from cycle_lab import policy_audit as world
from fork_lab import policy_audit as previous
from . import robot
from .score_protocol import verify_schedule


def project(plan,goal):
    """Validate the world fee and keep stage geometry fixed when changing the policy."""
    mapped = world.project(plan,goal)
    h = mapped.get('horizon')
    if h is None:
        return mapped
    # The upstream projection copied each row. Its fixed-cost slot now contains the world fee.
    for f in h['finalists']:
        extra = f['stage_cost_m']
        if not np.isfinite(extra) or abs(extra)>.025000001:
            raise ValueError('Invalid stage cost')
        f['fork_cost_m'] += extra
    return mapped


def audit(root,publish=False):
    return previous.audit(root,publish,bench=robot,schedule=verify_schedule,
                          project=project,bootstrap_seed=76083,label='V76')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
