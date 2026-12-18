"""Torque-free drift, support transitions and causal visual corrections."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.push import orient
from pose_lab.score import distance, penetration
from spatial_lab.vision import _world, inertia, free_step, feedback, refreshed


class SpatialVisionTests(unittest.TestCase):
    def setUp(self):
        grid = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]], float)
        self.layout = [(grid-grid.mean(0))*CELL]*5
        self.s = np.zeros((1, 5, 13))
        self.s[..., 6] = 1.
        self.s[..., 2] = FLOOR+HEIGHT/2
        self.z = np.zeros((1, 5, 8))
        self.raw = np.repeat(self.s[:, None, :, :7], 4, axis=1)
        self.extras = dict(rms=np.zeros((1, 4, 5)), prob=np.zeros((1, 4, 5, 5)))
        self.f = np.zeros((1, 48, 5, 3))

    def predict(self):
        return feedback(self.s, self.raw, self.extras, self.f, self.layout, self.z)

    def test_inertia_and_spatial_momentum(self):
        single = inertia([np.zeros((1, 2))])[0]
        expected = np.diag([CELL**2+HEIGHT**2, CELL**2+HEIGHT**2, 2*CELL**2])/12
        np.testing.assert_allclose(single, expected)
        tensor = inertia(self.layout)
        self.assertGreater(np.linalg.eigvalsh(tensor).min(), 0.)
        np.testing.assert_allclose(tensor, inertia([a+.3 for a in self.layout]))
        inverse = np.linalg.inv(tensor)
        R = orient(self.s)
        angular = np.broadcast_to([3., -4., 5.], (1, 5, 3))
        L = _world(R, tensor, angular)
        for _ in range(24):
            R = free_step(R, L, inverse, 1./HZ)
        final = _world(R, inverse, L)
        self.assertGreater(np.linalg.norm(final-angular), .1)
        np.testing.assert_allclose(np.linalg.det(R), 1., atol=1.e-10)
        np.testing.assert_allclose(_world(R, tensor, final), L, atol=1.e-12)
        np.testing.assert_allclose((L*angular).sum(-1), (L*final).sum(-1), rtol=.002)

    def test_flight_touches_down_and_friction_damps_yaw(self):
        self.s[..., 12] = 5.
        self.s[0, 0, 2] = .65
        self.s[0, 1, 2] += .02
        self.z[0, 2, 1] = -1.
        self.z[0, 3, 1] = 1.
        self.extras['rms'][:] = 1000.
        q = self.predict()[0, 1, :, 3:]
        angles = Rotation.from_quat(q).magnitude()
        self.assertAlmostEqual(angles[0], 1., places=5)
        self.assertLess(angles[1], angles[0])
        self.assertGreater(angles[1], angles[4])
        self.assertGreater(angles[2], angles[3])

    def test_support_and_quaternion_sign(self):
        self.s[..., 11] = 6.
        self.raw[..., 2] = .05
        self.raw[..., 3:7] = Rotation.from_euler('z', .4).as_quat()
        out = self.predict()
        self.assertLess(penetration(out, self.layout)['peak_mm'], 1.e-6)
        self.s[..., 3:7] *= -1
        self.raw[..., 3:7] *= -1
        d, a = distance(out, self.predict())
        self.assertLess(d.max()+a.max(), 1.e-8)

    def test_future_contact_and_force_only_release_later_samples(self):
        self.raw[..., 0] = .005
        locked = self.predict()
        self.assertLess(locked[..., 0].max(), .001)
        self.extras['prob'][0, 3, 0, 1] = 1.
        self.f[:, 36:, 2, 0] = 1.
        released = self.predict()
        np.testing.assert_array_equal(locked[:, :3], released[:, :3])
        np.testing.assert_allclose(released[0, 3, :3, 0], .005)
        np.testing.assert_array_equal(locked[:, :, 3:], released[:, :, 3:])

    def test_update_takes_effect_after_its_timestamp(self):
        def predictor(s, force, layout, model, context):
            b, steps = len(s), force.shape[1]//12
            poses = np.repeat(s[:, None, :, :7], steps, axis=1)
            return poses, dict(rms=np.zeros((b, steps, 5)), prob=np.zeros((b, steps, 5, 5)))

        updates = np.repeat(self.s[:, None], 3, axis=1)
        updates[0, :, :, 0] = np.array([.08, .16, .24])[:, None]
        updates[0, 1, 1] = np.nan
        force = np.zeros((1, 96, 5, 3))
        with patch('spatial_lab.model.forecast', side_effect=predictor):
            output = refreshed(self.s, force, self.layout, {}, self.z, updates, 5)
        for pred in output.values():
            np.testing.assert_allclose(pred[0, :, 0, 0], [0, 0, .08, .08, .08, .08, .24, .24])


if __name__ == '__main__':
    unittest.main()
