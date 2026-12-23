"""Check active collection and qualification against live RGB-D and impulse archives."""
from argparse import ArgumentParser
from pathlib import Path

from budget_lab.acquisition import audit
from . import robot,planner


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()),robot=robot,planner=planner,label='V75')
