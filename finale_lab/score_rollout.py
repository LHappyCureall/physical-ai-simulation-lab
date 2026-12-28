"""V120. Compare V115 and V119 on identical observed starts and executed actions."""
from argparse import ArgumentParser
from pathlib import Path

from lateral_lab import score_rollout as forecasts
from tandem_lab import score_rollout as previous
from reserve_lab import spin as v115
from . import robot, spin
from .score_protocol import DESIGN, compare_live, reference_uncertainty, rotation_targets, verify_cases


def setup():
    cache = forecasts.setup(bench=robot,model=spin,reference=v115)
    cache['history_from'] = spin.history_from
    cache['reference_history'] = True
    return cache


def analyze(root,block,mode,study,cache,layouts):
    result = forecasts.analyze(root,block,mode,study,cache,layouts,compare_live=compare_live)
    result['uncertainty_reference'] = reference_uncertainty(result['cases'])
    return result


def audit(root,publish=False):
    return previous.audit(root,publish,bench=robot,design=DESIGN,verify=verify_cases,
                          initialize=setup,parent='v115',measure=analyze,orientation=rotation_targets)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
