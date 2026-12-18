"""Causality, frame conventions and rigid support tests for V19 feedback."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from constrained_lab.vision import feedback, refreshed
from pose_lab.geometry import CELL, FLOOR, HEIGHT
from pose_lab.score import distance, penetration
from pose_lab.push import orient


class ConstrainedVisionTests(unittest.TestCase):
    def setUp(self):
        grid = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]], float)
        self.layout = [(grid-grid.mean(0))*CELL]*5
        self.state = np.zeros((1, 5, 13))
        self.state[..., 2] = .6
        self.state[..., 6] = 1.
        self.raw = np.repeat(self.state[:, None, :, :7], 4, axis=1)
        self.extras = dict(rms=np.zeros((1, 4, 5)), prob=np.zeros((1, 4, 5, 5)))
        self.force = np.zeros((1, 48, 5, 3))

    def correct(self):
        return feedback(self.state, self.raw, self.extras, self.force, self.layout)

    def test_world_spin_antipodal_and_finite_prior(self):
        q = Rotation.from_euler('y', .4)
        self.state[..., 3:7] = q.as_quat()
        self.state[..., 12] = 2.
        self.extras['rms'][:] = 1000.
        out = self.correct()
        expected = (Rotation.from_euler('z', .2)*q).as_matrix()
        np.testing.assert_allclose(orient(out)[0, 0, 0], expected, atol=1.e-8)
        np.testing.assert_allclose(orient(out)[:, 2:], orient(self.raw)[:, 2:], atol=1.e-8)
        np.testing.assert_allclose(np.linalg.det(orient(out)), 1., atol=1.e-10)
        self.state[..., 3:7] *= -1
        self.raw[..., 3:7] *= -1
        d, a = distance(out, self.correct())
        self.assertLess(d.max()+a.max(), 1.e-8)

    def test_support_stops_roll_and_reprojects(self):
        self.state[..., 10] = 4.
        airborne = self.correct()
        self.assertGreater(airborne[0, 0, 0, 3], .05)
        self.state[..., 2] = FLOOR+HEIGHT/2
        self.raw[..., 0] = .44
        self.raw[..., 2] = .06
        out = self.correct()
        np.testing.assert_allclose(out[..., 3:6], 0., atol=1.e-10)
        self.assertLess(penetration(out, self.layout)['peak_mm'], 1.e-6)
        self.assertLess(out[..., 0].max(), .38)

    def test_confidence_and_contact_damp_motion(self):
        self.state[..., 12] = 4.
        prediction = self.correct()
        self.extras['rms'][:] = .8
        inertial = self.correct()
        self.assertGreater(inertial[0, 0, 0, 5], prediction[0, 0, 0, 5])
        self.extras['prob'][0, 0, 0, 1] = .98
        contacted = self.correct()
        self.assertLess(contacted[0, 0, 1, 5], inertial[0, 0, 1, 5])
        np.testing.assert_array_equal(contacted[:, :, 2:], inertial[:, :, 2:])

    def test_future_contact_and_push_cannot_change_prefix(self):
        self.state[..., 2] = FLOOR+HEIGHT/2
        self.raw[..., 3:7] = Rotation.from_euler('y', .6).as_quat()
        before = self.correct()
        self.force[:, 36:, 0, 0] = 1.
        self.extras['prob'][:, 3, 1, 2] = 1.
        after = self.correct()
        np.testing.assert_array_equal(before[:, :3], after[:, :3])
        self.assertGreater(after[0, -1, 0, 4], .1)
        self.assertGreater(after[0, -1, 1, 4], .1)
        self.assertLess(penetration(after, self.layout)['peak_mm'], 1.e-6)

    def test_rejected_burst_extends_previous_prediction(self):
        def predictor(s, f, layout, w, z):
            count = len(s)
            n = f.shape[1]//12
            poses = np.repeat(s[:, None, :, :7], n, axis=1)
            return poses, dict(rms=np.zeros((count, n, 5)), prob=np.zeros((count, n, 5, 5)))

        force = np.zeros((1, 96, 5, 3))
        updates = np.repeat(self.state[:, None], 3, axis=1)
        updates[0, :, :, 0] = np.array([.08, .16, .24])[:, None]
        updates[0, 1, 3] = np.nan
        with patch('constrained_lab.model.forecast', side_effect=predictor):
            out = refreshed(self.state, force, self.layout, {}, np.zeros((1, 5, 8)), updates, 5)
        for poses in out.values():
            np.testing.assert_allclose(poses[0, :, 0, 0], [0, 0, .08, .08, .08, .08, .24, .24])


if __name__ == '__main__':
    unittest.main()
