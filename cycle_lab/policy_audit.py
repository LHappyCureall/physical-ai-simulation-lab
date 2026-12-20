"""V72 fixed-pool comparison including the world model's unchanged geometric cost."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from fork_lab import policy_audit as previous
from . import robot
from .score_protocol import verify_schedule


def project(plan,goal):
    """Keep the corrected path and fixed world cost for all checkpoint comparisons."""
    h = plan.get('horizon')
    if h is None:
        return plan
    pool = []
    for row in h['finalists']:
        if row['fork_cost_m']!=0. or not np.isfinite(row['world_cost_m']):
            raise ValueError('Expected only the V72 world term')
        miss = np.array([np.linalg.norm(np.asarray(row[key][-1][0][:2])-goal)
                         for key in ('unrotated','path')])
        progress = np.clip(.012-miss,0.,.005)
        fee = np.clip(.66*(miss[1]-miss[0])+progress[0]-progress[1],-.025,.025)
        np.testing.assert_allclose(fee,row['world_cost_m'],rtol=0.,atol=1.e-10)
        pool.append(dict(row,fork_cost_m=row['world_cost_m']))
    return dict(plan,horizon=dict(h,finalists=pool))


def audit(root,publish=False):
    return previous.audit(root,publish,bench=robot,schedule=verify_schedule,
                          project=project,bootstrap_seed=72083,label='V72')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
