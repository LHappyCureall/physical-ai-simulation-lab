"""V56 data capture in Isaac Sim."""
from functools import partial
import os
from continual_lab import robot as v51
from object_lab.observations import digest
from passage_lab import servo
from refine_lab.arm import collect
from . import planner,robot


def run(args):
    block = os.environ['TERMINAL_BLOCK']
    if (digest(args.model)!=digest(robot.MODEL) or args.renders!=6
            or args.split not in ('low','high') or block not in {**robot.BLOCKS,**robot.QUALIFY}):
        raise ValueError('Use the frozen V55 model and capture settings')
    collect(args,block,planner,robot.protocol,label='V56',select_servo=servo.select,
            shapes=partial(robot.arm_layout,block=block),
            extra=dict(policy_sha256=digest(robot.POLICY),hard_sha256=digest(robot.HARD),
                       onset_sha256=digest(robot.ONSET),v51_sha256=digest(v51.MODEL),
                       viability_sha256=digest(robot.VIABILITY),servo_hz=15,servo_low_hz=7.5,
                       feedback='RGB-D after each stroke, hand impulse and adaptive 7.5/15 Hz servo.'))
