"""Offline V29 impulse gate tests without torch, Kit, or recorded test worlds."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from adjoint_lab.vision import impulse_gate, refreshed
from coupled_lab.vision import correct_spin
from object_lab.observations import burst_states
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.representation import STRIDE


class AdjointVisionTests(unittest.TestCase):
    def setUp(self):
        cells = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]], float)
        self.layout = [(cells-cells.mean(0))*CELL]*5
        self.s = np.zeros((2, 5, 13))
        self.s[..., 0] = np.linspace(-.24, .24, 5)
        self.s[..., 6] = 1.
        self.s[..., 2] = FLOOR+HEIGHT/2
        self.z = np.zeros((2, 5, 8))
        self.forces = np.zeros((2, 72, 5, 3))
        self.samples = np.repeat(self.s[:, None, :, :7], 6, axis=1)

    def estimate(self):
        u = burst_states(self.samples)
        spin = correct_spin(self.samples, u, self.layout)
        gated, active = impulse_gate(self.samples, u, spin, self.layout, self.forces, self.z)
        return u, spin, gated, active

    def test_coincident_motion_changes_both_velocities(self):
        self.samples[0, 2, 1, 3:] = Rotation.from_euler('z', 6./HZ).as_quat()
        self.samples[0, 2, 1, 1] = .001
        raw, _, v, active = self.estimate()
        self.assertTrue(active[0, 0, 1])
        self.assertEqual(active.sum(), 1)
        self.assertAlmostEqual(raw[0, 0, 1, 12], 2.)
        self.assertGreater(v[0, 0, 1, 12], 5.8)
        self.assertGreater(v[0, 0, 1, 8], .1)
        np.testing.assert_array_equal(raw[..., :7], v[..., :7])
        self.samples[:, 1::3, :, 3:] *= -1
        np.testing.assert_allclose(self.estimate()[2][..., 7:], v[..., 7:])

    def test_isolated_spin_spike_retains_raw_restart(self):
        self.samples[0, 2, 1, 3:] = Rotation.from_euler('x', 5./HZ).as_quat()
        raw, spin, gated, active = self.estimate()
        self.assertFalse(active.any())
        self.assertGreater(abs(raw[0, 0, 1, 10]-spin[0, 0, 1, 10]), 1.)
        np.testing.assert_array_equal(gated, raw)

    def test_flight_gravity_and_command_lag_exclude_future_forces(self):
        self.samples[0, :3, 0, 2] = .35
        # Last difference minus the three-tick average is (ax,0,-g)/HZ.
        accel = np.array([6., 0., -9.81])
        self.samples[0, 1, 0, :3] -= accel/HZ**2
        self.forces[0, 22:24, 0, 0] = .225*accel[0]
        raw, _, gated, active = self.estimate()
        self.assertFalse(active.any())
        np.testing.assert_allclose(gated[0, 0, 0, 7:10], accel/HZ, atol=1.e-7)
        np.testing.assert_array_equal(gated[..., 10:], raw[..., 10:])
        self.forces[0, 24:, 0] = 99.
        np.testing.assert_array_equal(self.estimate()[2][:, 0], gated[:, 0])

    def test_missing_early_image_and_rejected_burst(self):
        self.samples[0, 0, 1] = np.nan
        self.samples[0, 2, 1, 3:] = Rotation.from_euler('z', .046).as_quat()
        self.samples[0, 2, 1, 1] = .002
        self.samples[1, 1, 4] = np.nan
        raw, _, v, active = self.estimate()
        self.assertFalse(active.any())
        self.assertTrue(np.isnan(v[1, 0]).all())
        np.testing.assert_array_equal(v, raw)

    def test_bound_displacement_correction_and_reject_extreme_jump(self):
        self.samples[0, 2, :2, 3:] = Rotation.from_euler('x', .1).as_quat()
        self.samples[0, 2, 0, 1] = .01
        self.samples[0, 2, 1, 1] = .02
        raw, _, v, active = self.estimate()
        self.assertTrue(active[0, 0, 0])
        self.assertFalse(active[0, 0, 1])
        self.assertLessEqual(abs(v[0, 0, 0, 8]-raw[0, 0, 0, 8]), .45)
        np.testing.assert_array_equal(v[0, 0, 1], raw[0, 0, 1])

    def predict(self, hz):
        def forecast(s, f, layout, w, z, mode):
            self.assertEqual(mode, 'adaptive')
            steps = f.shape[1]//STRIDE
            p = np.repeat(s[:, None, :, :7], steps, axis=1)
            p[..., 1] += np.arange(1, steps+1)[None, :, None]*.001+s[:, None, :, 12]*.01
            if w == 'v27':
                p[..., 1] += .02
            return p

        solver = types.SimpleNamespace(forecast=forecast)
        u, spin, v, _ = self.estimate()
        f = np.zeros((2, 3*(HZ//hz), 5, 3))
        with patch.dict(sys.modules, {'coupled_lab.model': solver}):
            return refreshed(self.s, f, self.layout, 'v29', 'v27', self.z, u, spin, v, hz)

    def test_latest_measurement_affects_strictly_later_predictions(self):
        before = self.predict(5)
        self.samples[0, 5, 1, 3:] = Rotation.from_euler('z', 6./HZ).as_quat()
        self.samples[0, 5, 1, 1] = .001
        after = self.predict(5)
        self.assertEqual(set(after), {'v27_raw', 'v28_feedback', 'raw', 'hold', 'spin', 'feedback'})
        for name in before:
            np.testing.assert_array_equal(before[name][:, :4], after[name][:, :4])
            np.testing.assert_array_equal(before[name][1], after[name][1])
        self.assertGreater(after['feedback'][0, 4, 1, 1], after['raw'][0, 4, 1, 1])
        self.assertAlmostEqual(after['v27_raw'][0, 4, 1, 1]-after['raw'][0, 4, 1, 1], .02)

    def test_drop_extends_current_solver_beyond_one_second(self):
        self.samples[0, 1, 4] = np.nan
        self.samples[0, 3:, :, 1] = .1
        result = self.predict(1)
        for k in ('raw', 'feedback'):
            np.testing.assert_allclose(result[k][0, :20, 0, 1], np.arange(1, 21)*.001)
            self.assertAlmostEqual(result[k][0, 20, 0, 1], .101)
        np.testing.assert_allclose(result['v27_raw'][..., 1]-result['raw'][..., 1], .02)
        np.testing.assert_allclose(result['hold'][0, :20, 0, 1], 0.)


if __name__ == '__main__':
    unittest.main()
