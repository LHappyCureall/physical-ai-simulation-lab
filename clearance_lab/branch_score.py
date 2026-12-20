"""Verify V63 restarts and reconstruct their V60 continuations."""
from argparse import ArgumentParser
from pathlib import Path

from budget_lab import planner,robot
from budget_lab.branch_score import audit
from . import branch


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--publish',action='store_true')
    print(audit(**vars(p.parse_args()),planner=planner,robot=robot,branch=branch))
