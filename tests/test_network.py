"""Analytic sanity checks only. PhysX performance is measured separately."""

import io
import json
import unittest

import numpy as np

from probe_push.network import fit, predict


def _examples(rng, n, noise):
    y = rng.uniform((0.16, 0.1), (0.34, 0.32), (n, 2))
    mass, mu = y[:, :1], y[:, 1:]
    # Constant opposing Coulomb force until the block stops.
    stop = (5 * 0.05) / (mass * mu * 9.81)
    t = np.minimum(np.arange(1, 19) / 60, stop)
    x = 0.5 * (5 / mass) * (t**2 - np.maximum(t - 0.05, 0)**2)
    x -= 0.5 * mu * 9.81 * t**2
    return x + rng.normal(0, noise, x.shape), y


class NetworkTests(unittest.TestCase):
    def test_interpolation_selection_and_reload(self):
        rng = np.random.default_rng(17)
        train = _examples(rng, 256, 0)
        xv, yv = _examples(rng, 64, 0.0005)
        xt, yt = _examples(rng, 128, 0.0005)
        model, history = fit(*train, xv, yv)
        json.dumps(history, allow_nan=False)
        val_loss = np.mean((np.log(predict(model, xv)) - np.log(yv))**2)
        self.assertAlmostEqual(val_loss, min(r["val_log_mse"] for r in history))
        estimates = predict(model, xt)
        self.assertEqual(estimates.shape, yt.shape)
        self.assertTrue(np.all(estimates > 0))
        relative_mae = np.mean(np.abs(estimates / yt - 1), axis=0)
        self.assertLess(relative_mae[0], 0.02)
        self.assertLess(relative_mae[1], 0.05)
        stream = io.BytesIO()
        np.savez(stream, **model)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as reloaded:
            np.testing.assert_array_equal(predict(reloaded, xt), estimates)

    def test_invalid_shape_nonfinite_trace_and_nonpositive_labels(self):
        x, y = _examples(np.random.default_rng(2), 8, 0)
        with self.assertRaises(ValueError):
            fit(x[:, :-1], y, x, y)
        with self.assertRaises(ValueError):
            fit(x, y, np.full_like(x, np.nan), y)
        with self.assertRaises(ValueError):
            fit(x, y * 0, x, y)
