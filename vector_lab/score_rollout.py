"""V104. Compare V98 and V102 on identical observed starts and executed actions."""
from argparse import ArgumentParser
from pathlib import Path

from lateral_lab import score_rollout as forecasts
from tandem_lab import score_rollout as previous, spin as v98
from . import robot, spin
from .score_protocol import DESIGN, verify_cases


def setup():
    return forecasts.setup(bench=robot,model=spin,reference=v98)


analyze = previous.analyze


def audit(root,publish=False):
    return previous.audit(root,publish,bench=robot,design=DESIGN,verify=verify_cases,
                          initialize=setup,parent='v98',measure=analyze)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
