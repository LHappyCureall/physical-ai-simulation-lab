"""Unit tests for the probe, control law and scoring, independent of either engine."""
import unittest

import numpy as np

from probe_push.control import identify, observe, plan, score
from probe_push.verify import _inverse, _outcomes


def _trace(n, hz):
    return {k: np.zeros((n, 3*hz + 1, 3)) for k in ("xyz", "velocity")}


class ControlTests(unittest.TestCase):
    def test_inverse_recovers_sliding_and_early_stopping_objects(self):
        params = np.array([[.16, .10], [.25, .20], [.39, .41]])
        mass, mu = params.T
        for hz in (120, 240, 480):
            with self.subTest(hz=hz):
                trace = _trace(len(params), hz)
                x = trace["xyz"][:, :, 0]
                x[:, 0] = .73  # the sensor must report motion, not absolute pose
                v = np.zeros_like(mass)
                for k in range(1, 3*hz + 1):
                    applied = 5. if k <= hz // 20 else 0.
                    v = np.maximum(v + (applied / mass - 9.81 * mu) / hz, 0.)
                    x[:, k] = x[:, k-1] + v / hz
                obs = observe(trace, 0., hz)
                self.assertGreater(obs[0, -1], obs[0, -2])
                self.assertEqual(obs[-1, -1], obs[-1, -2])
                np.testing.assert_allclose(identify(obs, hz), params, atol=1e-11, rtol=0)
                if hz == 240:
                    np.testing.assert_allclose(_inverse(obs), params, atol=1e-11, rtol=0)

    def test_probe_window_noise_and_validation(self):
        run = _trace(2, 240)
        run["xyz"][:, :, 0] = np.arange(721) + 13.
        noise = np.arange(36).reshape(2, 18) / 1000
        samples = observe(run, noise)
        np.testing.assert_allclose(samples, np.arange(4, 73, 4) + noise)
        for bad in (samples[:, 1:], samples[0], np.full_like(samples, np.nan)):
            with self.assertRaises(ValueError):
                identify(bad)
        with self.assertRaises(ValueError):
            identify(samples, 100)

    def test_plan_roundtrip_and_saturation(self):
        params = np.array([[.16, .10], [.25, .20], [.39, .41]])
        goals = np.array([.18, .35, .55])
        mass, mu = params.T
        force = plan(params, goals)
        launch_speed = .05 * (force / mass - mu * 9.81)
        travel = .025 * launch_speed + launch_speed**2 / (2 * mu * 9.81)
        np.testing.assert_allclose(travel, goals, rtol=1e-13)
        np.testing.assert_array_equal(plan(params, goals * 1e4), np.full(3, 20.))

    def test_hit_needs_final_position_and_full_tail_speed(self):
        for hz in (120, 240, 480):
            with self.subTest(hz=hz):
                trace = _trace(6, hz)
                xyz, v = trace["xyz"], trace["velocity"]
                xyz[:, :, 2] = .01
                xyz[:, 0, 0] = .5
                xyz[:, -1, 0] = .75
                xyz[1, -1, 0] += .021
                v[2, -1-hz//10, 2] = .011   # exactly 100 ms before the end
                v[3, -2-hz//10, 1] = .020   # one frame before the window
                v[4, -1, 1:] = .008         # Euclidean norm exceeds 10 mm/s
                v[5, -1, 0] = .010          # inclusive limit
                goals = np.full(6, .25)
                result = score(trace, goals, hz)
                np.testing.assert_array_equal(result["hit"], [True, False, False, True, False, True])
                _outcomes(result, goals)
                result["hit"][2] = True
                with self.assertRaises(AssertionError):
                    _outcomes(result, goals)

    def test_incomplete_or_nonfinite_simulations_cannot_score(self):
        for key in ("xyz", "velocity"):
            for corrupt in ("truncated", "nonfinite"):
                with self.subTest(key=key, corrupt=corrupt):
                    trace = _trace(1, 240)
                    if corrupt == "truncated":
                        trace[key] = trace[key][:, :-1]
                    else:
                        trace[key][0, 10, 1] = np.nan
                    with self.assertRaises(ValueError):
                        score(trace, np.array([.18]))
