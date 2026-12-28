"""Shared Isaac Sim bench with stage-specific weights and RGB-D scans."""
from functools import partial
import os

from object_lab.observations import digest
from passage_lab import servo
from refine_lab.arm import collect
from . import planner, robot


def run(args):
    block = os.environ['ANCHOR_BLOCK']
    checkpoint = robot.MODEL
    if (digest(args.model)!=digest(checkpoint) or args.renders!=6
            or args.split not in robot.protocol(block)[1]):
        raise ValueError('Use the correct frozen checkpoint and scene')
    collect(args,block,planner,robot.protocol,label='V108',
            select_servo=servo.select,shapes=partial(robot.arm_layout,block=block),
            extra=dict(seed_sha256=digest(robot.SEED),second_sha256=digest(robot.SECOND),
                       control_sha256=digest(robot.CONTROL),basegen_sha256=digest(robot.BASEGEN),
                       frozen_sha256=digest(robot.FROZEN),world_sha256=digest(robot.WORLD),
                       policy_sha256=digest(robot.POLICY),hard_sha256=digest(robot.HARD),
                       viability_sha256=digest(robot.VIABILITY),servo_hz=15,servo_low_hz=7.5,
                       feedback='Target-first RGB-D after strokes and 7.5/15 Hz visual feedback.'))
