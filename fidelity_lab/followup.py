"""Reuse the original camera and trajectory recording path with disjoint seeds."""
from . import arm


def run(args):
    arm.run(args, followup='refit' if 'refit' in args.modes else True)
