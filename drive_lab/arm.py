"""Shared Isaac Sim bench with stage-specific weights and RGB-D scans."""
from functools import partial
import os

from continual_lab import robot as v51
from object_lab.observations import digest
from passage_lab import servo
from refine_lab.arm import collect
from . import planner, robot


def run(args):
    block = os.environ['DRIVE_BLOCK']
    checkpoint = {'round1':robot.SEED,
                  'round2':robot.ROOT/'learning/round1/weights.npz'}.get(block,robot.MODEL)
    if (digest(args.model)!=digest(checkpoint) or args.renders!=6
            or args.split not in robot.protocol(block)[1]):
        raise ValueError('Use the correct frozen checkpoint and scene')
    collect(args,block,planner,robot.protocol,label='V79' if block in robot.ADAPT else 'V80',
            select_servo=servo.select,shapes=partial(robot.arm_layout,block=block),
            extra=dict(drive_sha256=digest(robot.DRIVE),world_sha256=digest(robot.WORLD),library_sha256=digest(robot.LIBRARY),policy_sha256=digest(robot.POLICY),hard_sha256=digest(robot.HARD),
                       onset_sha256=digest(robot.ONSET),v51_sha256=digest(v51.MODEL),
                       terminal_sha256=digest(robot.TERMINAL),seed_sha256=digest(robot.SEED),
                       budget_sha256=digest(robot.PREVIOUS),
                       viability_sha256=digest(robot.VIABILITY),servo_hz=15,servo_low_hz=7.5,
                       feedback='Target-first RGB-D after strokes and 7.5/15 Hz visual feedback.'))
