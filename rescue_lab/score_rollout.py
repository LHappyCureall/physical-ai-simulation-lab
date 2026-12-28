"""V112. Compare V106 and V111 on identical observed starts and executed actions."""
from argparse import ArgumentParser
from pathlib import Path

from lateral_lab import score_rollout as forecasts
from tandem_lab import score_rollout as previous
from anchor_lab import spin as v106
from . import robot, spin
from .score_protocol import DESIGN, compare_live, reference_uncertainty, verify_cases


def setup():
    cache = forecasts.setup(bench=robot,model=spin,reference=v106)
    cache['history_from'] = spin.history_from
    return cache


def analyze(root,block,mode,study,cache,layouts):
    result = forecasts.analyze(root,block,mode,study,cache,layouts,compare_live=compare_live)
    result['uncertainty_reference'] = reference_uncertainty(result['cases'])
    return result


def audit(root,publish=False):
    return previous.audit(root,publish,bench=robot,design=DESIGN,verify=verify_cases,
                          initialize=setup,parent='v106',measure=analyze)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
