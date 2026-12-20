"""Regression checks for the deployed V42 planner, camera schedule and replay."""
from pathlib import Path
import unittest

import numpy as np

from refine_lab import planner, replay, servo
from refine_lab.robot import MODEL
from unified_lab.arm_score import _scan
from object_lab.observations import digest


class TestServo(unittest.TestCase):
    def setUp(self):
        self.start = np.zeros((3, 7))
        self.start[:, -1] = 1.
        self.start[:, 0] = [.4, .54, .59]
        self.end = self.start.copy()
        self.end[0, 0] += .055
        self.goal = np.array([.5, 0.])
        self.command = np.array([.32, 0., .4, 0., .402])

    def response(self, seen, previous=(0., 0.)):
        return servo.feedback(seen, self.start, self.start, self.goal, self.command,
                              self.end, 64, np.array(previous))

    def test_no_final_or_out_of_phase_exposure(self):
        self.assertEqual(list(servo.schedule(self.command)), [48, 64, 80])
        self.assertFalse(servo.enabled('full', 0, {}))
        self.assertFalse(servo.enabled('v38', 1, {}))
        self.assertFalse(servo.enabled('blind', 1, {}))
        self.assertFalse(servo.enabled('full', 1, dict(commands=[[]], horizon=dict(body=1))))

    def test_opposes_side_error_and_limited_rate(self):
        seen = self.end.copy()
        seen[0, 1] += .014
        request = self.response(seen)
        self.assertLess(request[1], 0.)
        self.assertLessEqual(np.linalg.norm(request), .0035)
        self.assertLessEqual(np.linalg.norm(servo.ramp(np.zeros(2), request, 1)), .000851)

    def test_visible_neighbor_can_brake_on_target_occlusion(self):
        seen = self.start.copy()
        seen[0] = np.nan
        seen[1, 0] += .023
        first = self.response(seen)
        self.assertLess(first[0], 0.)
        self.assertLessEqual(np.linalg.norm(first), .010)
        np.testing.assert_allclose(self.response(np.full_like(seen, np.nan), first), first)

    def test_path_constraint_is_not_endpoint_only(self):
        poses = np.broadcast_to(self.start, (2, 5, 1, 3, 7))
        peaks = np.zeros((2, 5, 1))
        peaks[1, 3, 0] = .0201
        q = risk = np.zeros(2)
        _, bound, _ = planner.objective(poses, peaks, self.start, self.goal, q, risk)
        np.testing.assert_array_equal(bound <= .020, [True, False])

    def test_both_published_films_replay_from_sensor_data(self):
        root = Path(MODEL).parents[1]/'paired'
        models = planner.load_models()
        try:
            for part in ('high', 'low'):
                src = root/part
                scan = _scan(src/'scan.npz', digest(src/'scan.npz'))
                if 'engine' not in models[2]:
                    planner.warmup(models, scan[2], gpu=False)
                self.assertEqual(replay.episode(src, 'full-000', models, scan), (5, 10))
        finally:
            if 'engine' in models[2]:
                models[2]['engine'].close()


if __name__ == '__main__':
    unittest.main()
