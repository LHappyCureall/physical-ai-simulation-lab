"""Repeat V26 on new layouts with an intervention before the stroke."""
from spatial_lab.arm import run as _run
from . import guard
from .guard_robot import V22_WEIGHTS, arm_layout, robot


def run(args):
    _run(args,controller=guard,layouts=robot,shapes=arm_layout,
         studio='guard',baseline=V22_WEIGHTS,digest_key='v22_sha256')
