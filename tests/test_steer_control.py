import unittest

import numpy as np

from refine_lab import servo as fixed
from steer_lab import servo
from steer_lab.audit import key
from steer_lab.planner import Recovery
from steer_lab.robot import protocol


class Control(unittest.TestCase):
    def test_worlds_are_paired_across_methods(self):
        modes, _, layouts = protocol('pilot')
        self.assertEqual(modes, ('v42', 'novalue', 'fixed', 'full'))
        self.assertEqual(len({key(x) for split in ('low','high') for x in layouts(split)}), 12)

    def test_no_camera_on_probe_or_obstacle(self):
        plan = dict(commands=[[0.]*5], horizon=dict(body=1))
        self.assertIsNone(servo.select('full', 0, plan))
        self.assertIsNone(servo.select('full', 1, plan))

    def test_high_risk_retains_full_feedback_rate(self):
        command = np.array([.3, 0., .39, 0., .46])
        h = dict(body=0, stage='align', peak_mm=10.)
        plan = dict(commands=[command.tolist()], horizon=h, sigma_mm=2.)
        policy = servo.select('full', 1, plan)
        self.assertEqual(list(policy.schedule(command)), [48, 80])
        self.assertIs(servo.select('fixed', 1, plan), fixed)
        self.assertIs(servo.select('v42', 1, plan), fixed)
        h['peak_mm'] = 13.
        self.assertIs(servo.select('full', 1, plan), fixed)
        h.update(peak_mm=0., stage='finish')
        self.assertIs(servo.select('full', 1, plan), fixed)

    def test_progress_does_not_prefer_overshoot(self):
        pose = np.zeros((3, 7))
        goal = np.array([.1, 0.])
        paths = np.zeros((3, 5, 1, 3, 7))
        paths[:, :, 0, 0, 0] = np.array([.05, .1, .13])[:, None]
        a = Recovery(None).rank(paths, np.zeros(3), np.zeros(3), pose, goal, None, 1)
        self.assertGreater(a[0], a[1])
        self.assertEqual(a[1], a[2])
