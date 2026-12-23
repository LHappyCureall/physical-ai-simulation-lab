"""V80 checkpoint sensitivity at fixed geometry, reach, risk and world-model costs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from stage_lab import policy_audit as stage
from fork_lab import policy_audit as previous
from . import robot
from .acquisition import verify_models
from .score_protocol import verify_schedule


def project(plan,goal):
    """Preserve the new fixed costs in the upstream projection's independent cost slot."""
    projected = stage.project(plan,goal)
    if 'horizon' not in projected:
        return projected
    for f in projected['horizon']['finalists']:
        drive,risk = f['drive_cost_m'],f['guard_cost_m']
        if not (abs(drive)<=.030000001 and 0.<=risk<=.025000001):
            raise ValueError('Drive or risk charge out of bounds')
        peak = np.mean(sorted(r[0] for r in f['raw_peaks_mm'])[-2:])
        check = min(.025,.00095*max(0.,10.-f['clearance_mm'])+.00085*max(0.,peak-14.)
                    +.00023*max(0.,f['sigma_mm']-3.))
        np.testing.assert_allclose(check,risk,rtol=0.,atol=1.e-10)
        f['fork_cost_m'] += drive+risk
    return projected


def audit(root,publish=False):
    verify_models(root,'paired')
    return previous.audit(root,publish,bench=robot,schedule=verify_schedule,project=project,
                          bootstrap_seed=80083,label='V80')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
