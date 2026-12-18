"""Offline tests of recursive rollouts, contact gating and visual restarts."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.score import distance, penetration
from recursive_lab.vision import _ballistic, _swept_contact, feedback, refreshed


class RecursiveVisionTests(unittest.TestCase):
    def setUp(self):
        grid = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]], float)
        self.layout = [(grid-grid.mean(0))*CELL]*5
        self.s = np.zeros((1, 5, 13))
        self.s[0, :, 0] = np.linspace(-.24, .24, 5)
        self.s[..., 6] = 1.
        self.s[..., 2] = FLOOR+HEIGHT/2
        self.z = np.zeros((1, 5, 8))
        self.raw = np.repeat(self.s[:, None, :, :7], 4, axis=1)
        self.f = np.zeros((1, 48, 5, 3))

    def predict(self):
        return feedback(self.s, self.raw, self.f, self.layout, self.z)

    def test_crossing_catches_contact_and_static_pair_stays_locked(self):
        before = self.s.copy()
        after = before.copy()
        after[:, :2, 0] = after[:, :2, 0][:, ::-1]
        active = np.zeros((1, 5), bool)
        risk = _swept_contact(before, after, self.layout, active)
        np.testing.assert_array_equal(risk, 0.)
        active[0, 0] = True
        crossed = _swept_contact(before, after, self.layout, active)
        np.testing.assert_array_equal(crossed, [[1., 1., 0., 0., 0.]])

    def test_future_force_or_position_cannot_release_an_earlier_pose(self):
        self.raw[..., 1] = .006
        quiet = self.predict()
        self.assertLess(abs(quiet[..., 1]).max(), .001)
        self.f[:, 36:, 1, 0] = 1.
        self.raw[:, 3, 1, 0] = self.raw[:, 3, 2, 0]-.02
        moved = self.predict()
        np.testing.assert_array_equal(quiet[:, :3], moved[:, :3])
        self.assertGreater(moved[0, 3, 2, 1], .005)
        np.testing.assert_array_equal(moved[:, :, 3:], quiet[:, :, 3:])

    def test_ballistic_prediction_uses_mass_and_time_order(self):
        self.z[0, 0, 0] = -1.
        self.z[0, 1, 0] = 1.
        self.f[:, 12:24, :2, 1] = .7
        world = _ballistic(self.s, self.f, self.z, 2)
        self.assertEqual(world[0, 0, 0, 1], 0.)
        self.assertGreater(world[0, 1, 0, 1], world[0, 1, 1, 1])
        expected = FLOOR+HEIGHT/2-9.81*12*13/(2*HZ**2)
        np.testing.assert_allclose(world[0, 0, :, 2], expected)

    def test_spin_feedback_respects_quaternion_symmetry_and_support(self):
        self.s[..., 2] = .45
        self.s[..., 12] = 3.
        self.raw[..., 2] = .05
        self.raw[..., 3:] = Rotation.from_euler('x', .2).as_quat()
        p = self.predict()
        self.assertGreater(p[0, 0, 0, 5], .08)
        self.assertLess(penetration(p, self.layout)['peak_mm'], 1.e-6)
        self.s[..., 3:7] *= -1
        self.raw[..., 3:] *= -1
        xyz, angle = distance(p, self.predict())
        self.assertLess(xyz.max()+angle.max(), 1.e-8)

    def test_rejected_updates_extend_previous_forecast(self):
        def predictor(state, force, layout, w, z):
            steps = force.shape[1]//12
            return np.repeat(state[:, None, :, :7], steps, axis=1)

        updates = np.repeat(self.s[:, None], 3, axis=1)
        updates[0, :, :, 1] = np.array([.08, .16, .24])[:, None]
        updates[0, 1, 2] = np.nan
        controls = np.zeros((1, 96, 5, 3))
        with patch.dict(sys.modules, {'recursive_lab.model': types.SimpleNamespace(forecast=predictor)}):
            out = refreshed(self.s, controls, self.layout, {}, self.z, updates, 5)
        self.assertEqual(set(out), {'raw', 'hold', 'feedback'})
        for p in out.values():
            np.testing.assert_allclose(p[0, :, 0, 1], [0., 0., .08, .08, .08, .08, .24, .24])

    def test_wrong_schedule_rejected(self):
        predictor = types.SimpleNamespace(forecast=None)
        with patch.dict(sys.modules, {'recursive_lab.model': predictor}), self.assertRaises(ValueError):
            refreshed(self.s, self.f, self.layout, {}, self.z, np.empty((1, 0, 5, 13)), 5)


if __name__ == '__main__':
    unittest.main()
