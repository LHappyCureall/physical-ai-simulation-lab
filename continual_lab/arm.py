"""Run the fixed V52 protocol on the shared RGB-D bench."""
import os
from object_lab.observations import digest
from passage_lab import servo
from refine_lab.arm import collect
from . import planner,robot


def run(args):
    block = os.environ['CONTINUAL_BLOCK']
    if (digest(args.model)!=digest(robot.MODEL) or args.renders!=6
            or args.split not in ('low','high') or block not in robot.BLOCKS):
        raise ValueError('Use the frozen V51 model and V52 capture settings')
    collect(args,block,planner,robot.protocol,label='V52',select_servo=servo.select,
            extra=dict(policy_sha256=digest(robot.POLICY),hard_sha256=digest(robot.HARD),
                       viability_sha256=digest(robot.VIABILITY),servo_hz=15,servo_low_hz=7.5,
                       feedback='RGB-D after each stroke, hand impulse and adaptive 7.5/15 Hz servo.'))
