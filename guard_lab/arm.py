"""Shared Isaac Sim bench with stage-specific weights and RGB-D scans."""
from functools import partial
import os

from object_lab.observations import digest
from . import servo
from refine_lab.arm import collect
from . import planner, robot


def run(args):
    block = os.environ['GUARD_BLOCK']
    checkpoint = robot.MODEL
    if (digest(args.model)!=digest(checkpoint) or args.renders!=6
            or args.split not in robot.protocol(block)[1]):
        raise ValueError('Use the correct frozen checkpoint and scene')
    collect(args,block,planner,robot.protocol,label='V124',
            select_servo=servo.select,shapes=partial(robot.arm_layout,block=block),
            extra=dict(solver_workers=planner.WORKERS,early_sha256=digest(robot.EARLY),
                       regress_sha256=digest(robot.REGRESS),value_sha256=digest(robot.VALUE),tip_sha256=digest(robot.TIP),
                       reach_model_sha256=digest(robot.REACH),lift_sha256=digest(robot.LIFT),servo_fast_hz=30,
                       seed_sha256=digest(robot.SEED),second_sha256=digest(robot.SECOND),
                       control_sha256=digest(robot.CONTROL),basegen_sha256=digest(robot.BASEGEN),
                       frozen_sha256=digest(robot.FROZEN),world_sha256=digest(robot.WORLD),
                       policy_sha256=digest(robot.POLICY),hard_sha256=digest(robot.HARD),
                       viability_sha256=digest(robot.VIABILITY),servo_hz=15,servo_low_hz=7.5,
                       feedback='RGB-D after strokes and 7.5/15/30 Hz visual feedback including guarded lift.'))
