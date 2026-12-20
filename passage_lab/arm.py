"""Opt into the shared Franka bench with the V46 controller."""
import os

from object_lab.observations import digest
from refine_lab.arm import collect
from . import planner, servo
from .robot import HARD, VIABILITY, protocol


def run(args):
    collect(args, os.environ['PASSAGE_BLOCK'], planner, protocol, label='V46',
            select_servo=servo.select, extra=dict(hard_sha256=digest(HARD), viability_sha256=digest(VIABILITY),
            feedback='RGB-D after each stroke plus hand impulse. Adaptive 7.5 or 15 Hz during target pushes.',
            servo_hz=15, servo_low_hz=7.5))
