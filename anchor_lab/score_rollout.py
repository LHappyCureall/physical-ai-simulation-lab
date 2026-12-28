"""V108. Compare V102 and V106 on identical observed starts and executed actions."""
from argparse import ArgumentParser
from pathlib import Path

from lateral_lab import score_rollout as forecasts
from tandem_lab import score_rollout as previous
from vector_lab import spin as v102
from . import robot, spin
from .score_protocol import DESIGN, verify_cases


def setup():
    return forecasts.setup(bench=robot,model=spin,reference=v102)


analyze = previous.analyze


def audit(root,publish=False):
    return previous.audit(root,publish,bench=robot,design=DESIGN,verify=verify_cases,
                          initialize=setup,parent='v102',measure=analyze)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
