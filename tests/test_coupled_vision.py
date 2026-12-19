"""Offline V28 restart tests without torch, Kit, or recorded test worlds."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from coupled_lab.vision import correct_spin, refreshed
from object_lab.observations import burst_states
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.representation import STRIDE


class CoupledVisionTests(unittest.TestCase):
    def setUp(self):
        cells = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]], float)
        self.layout = [(cells-cells.mean(0))*CELL]*5
        self.s = np.zeros((2, 5, 13))
        self.s[..., 0] = np.linspace(-.24, .24, 5)
        self.s[..., 6] = 1.
        self.s[..., 2] = FLOOR+HEIGHT/2
        self.z = np.zeros((2, 5, 8))
        self.samples = np.repeat(self.s[:, None, :, :7], 6, axis=1)

    def estimate(self):
        u = burst_states(self.samples)
        return u, correct_spin(self.samples, u, self.layout)

    def test_contact_prefers_recent_spin_and_preserves_other_channels(self):
        self.samples[0, 2, 1, 3:] = Rotation.from_euler('z', 6./HZ).as_quat()
        self.samples[0, 2, 1, 1] = .001
        u, v = self.estimate()
        self.assertAlmostEqual(u[0, 0, 1, 12], 2.)
        self.assertGreater(v[0, 0, 1, 12], 5.8)
        np.testing.assert_array_equal(u[..., :10], v[..., :10])
        np.testing.assert_array_equal(v[1], u[1])
        self.samples[:, 1::3, :, 3:] *= -1
        np.testing.assert_allclose(self.estimate()[1][..., 10:], v[..., 10:])

    def test_constant_world_spin_and_missing_early_image(self):
        positions = np.array([-3, -1, 0])*(4./HZ)
        initial = Rotation.from_euler('zy', [.2, .7])
        rotating = Rotation.from_euler('x', positions)*initial
        self.samples[0, :3, 2, 3:] = rotating.as_quat()
        self.samples[0, 3:, 2, 3:] = rotating.as_quat()
        self.samples[0, 3, 2] = np.nan
        _, v = self.estimate()
        np.testing.assert_allclose(v[0, :, 2, 10:], [[4., 0., 0.]]*2, atol=1.e-10)

    def test_stationary_jitter_and_uncorroborated_jump(self):
        self.samples[0, 2, 2, 3:] = Rotation.from_euler('z', .15/HZ).as_quat()
        self.samples[0, 4, 2, 3:] = Rotation.from_euler('z', .2).as_quat()
        self.samples[1, 1, 3] = np.nan
        u, v = self.estimate()
        self.assertGreater(abs(u[0, 0, 2, 12]), .01)
        np.testing.assert_array_equal(v[0, :, 2, 10:], 0.)
        self.assertTrue(np.isnan(v[1, 0]).all())
        np.testing.assert_array_equal(v[1, 1], u[1, 1])

    def predict(self, hz):
        def forecast(s, f, layout, w, z, mode):
            self.assertEqual(mode, 'adaptive')
            steps = f.shape[1]//STRIDE
            p = np.repeat(s[:, None, :, :7], steps, axis=1)
            p[..., 1] += np.arange(1, steps+1)[None, :, None]*.001+s[:, None, :, 12]*.01
            if w == 'v25':
                p[..., 1] += .02
            return p

        solver = types.SimpleNamespace(forecast=forecast)
        u, v = self.estimate()
        f = np.zeros((2, 3*(HZ//hz), 5, 3))
        with patch.dict(sys.modules, {'implicit_lab.model': solver, 'coupled_lab.model': solver}):
            return refreshed(self.s, f, self.layout, 'v27', 'v25', self.z, u, v, hz)

    def test_latest_measurement_affects_strictly_later_predictions(self):
        before = self.predict(5)
        self.samples[0, 5, 1, 3:] = Rotation.from_euler('z', 6./HZ).as_quat()
        after = self.predict(5)
        self.assertEqual(set(after), {'v25_raw', 'raw', 'hold', 'feedback'})
        for name in before:
            np.testing.assert_array_equal(before[name][:, :4], after[name][:, :4])
            np.testing.assert_array_equal(before[name][1], after[name][1])
        self.assertGreater(after['feedback'][0, 4, 1, 1], after['raw'][0, 4, 1, 1])
        self.assertAlmostEqual(after['v25_raw'][0, 4, 1, 1]-after['raw'][0, 4, 1, 1], .02)

    def test_drop_extends_current_solver_beyond_one_second(self):
        self.samples[0, 1, 4] = np.nan
        self.samples[0, 3:, :, 1] = .1
        result = self.predict(1)
        for k in ('raw', 'feedback'):
            np.testing.assert_allclose(result[k][0, :20, 0, 1], np.arange(1, 21)*.001)
            self.assertAlmostEqual(result[k][0, 20, 0, 1], .101)
        np.testing.assert_allclose(result['v25_raw'][..., 1]-result['raw'][..., 1], .02)
        np.testing.assert_allclose(result['hold'][0, :20, 0, 1], 0.)


if __name__ == '__main__':
    unittest.main()
