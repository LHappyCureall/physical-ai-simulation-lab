"""Optional integration checks against the MuJoCo engine."""

import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("mujoco") is not None:
    from probe_push.mujoco_backend import simulate


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo is optional")
class MuJoCoReplayTests(unittest.TestCase):
    def test_pulse_duration_and_sample_times(self):
        # With negligible friction, v rises by F*dt/m each step for 50 ms.
        for hz in (120, 240, 480):
            with self.subTest(hz=hz):
                run = simulate([0.25], [0.0], [5.0], hz)
                for key in ("xyz", "velocity"):
                    self.assertEqual(run[key].shape, (1, 3 * hz + 1, 3))
                expected = 20.0 * np.minimum(0.05, np.arange(3 * hz + 1) / hz)
                np.testing.assert_allclose(run["velocity"][0, :, 0], expected, atol=4e-4)

    def test_stopping_distance_and_static_friction(self):
        mass = np.array([0.25, 0.35, 0.25, 0.25, 0.25])
        mu = np.array([0.2, 0.2, 0.3, 0.2, 0.2])
        force = np.array([5.0, 5.0, 5.0, 0.3, 0.0])
        # Under Coulomb friction the total travel is pulse displacement plus
        # coasting distance. Allow 1 mm for compliant contacts and integration.
        a = np.maximum(force / mass - mu * 9.81, 0)
        ideal = 0.5 * a * 0.05**2 + (a * 0.05)**2 / (2 * mu * 9.81)
        run = simulate(mass, mu, force)
        xyz = run["xyz"]
        np.testing.assert_allclose(xyz[:, 0], np.tile([0, 0, 0.01], (5, 1)), atol=1e-4)
        np.testing.assert_allclose(xyz[:, -1, 0], ideal, atol=1e-3)
        np.testing.assert_allclose(xyz[3:, :, 0], 0, atol=2e-5)
        np.testing.assert_allclose(xyz[:, :, 1], 0, atol=1e-6)
        np.testing.assert_allclose(run["velocity"][:, -1], 0, atol=1e-5)
        # A repeated model in the batch must not inherit another run's state.
        solo = simulate(mass[:1], mu[:1], force[:1])
        np.testing.assert_allclose(xyz[:1], solo["xyz"], atol=1e-10)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            simulate([0.25, 0.35], [0.2], [5.0])
        with self.assertRaises(ValueError):
            simulate([0.25], [np.nan], [5.0])
        with self.assertRaises(ValueError):
            simulate([0.25], [0.2], [5.0], hz=119)
