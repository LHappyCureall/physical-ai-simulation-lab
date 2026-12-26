"""Measure V88 conditional XY, SO(3) and yaw forecasts on issued Franka commands."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

from cycle_lab import score_rollout as cycle
from . import robot
from .score_protocol import DESIGN, verify_cases


@lru_cache(maxsize=1)
def frozen(net):
    """Assert that the embedded control has the exact V82 checkpoint before using it."""
    import torch
    from . import world
    prior = net.prior
    stored = world.load(robot.v84.WORLD)
    torch.testing.assert_close(prior.state_dict(), stored.state_dict(), atol=0., rtol=0.)
    return stored


def reference(net, *args):
    from . import world
    return world.apply(frozen(net), *args)[0]


def analyze(root, block, mode, study, cache, layouts):
    from . import world
    return cycle.analyze(root, block, mode, study, cache, layouts, correction=world.apply,
                         reference=reference if block == 'paired' else None)


def audit(root, publish=False):
    from . import world
    from .score_protocol import stability
    data = cycle.audit(root,publish,bench=robot,design=DESIGN,verify=verify_cases,
                       model=world,reference=reference)
    print('Four-step stability',stability(data['paired']['full']))
    return data


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
