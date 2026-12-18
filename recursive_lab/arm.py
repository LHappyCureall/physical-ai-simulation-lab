"""Use the audited V22 joint-driven arm, changing only the trial protocol and controller."""
from spatial_lab.arm import run as _run
from . import planner
from .robot import V22_WEIGHTS, arm_layout, robot


def run(args):
    _run(args, controller=planner, layouts=robot, shapes=arm_layout,
         studio='residual', baseline=V22_WEIGHTS, digest_key='v22_sha256')
