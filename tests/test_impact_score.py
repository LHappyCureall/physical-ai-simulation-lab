import unittest
import numpy as np
from impact_lab.ensemble import candidates, CADENCE
from impact_lab.score import windows, paired, project, overlap, blend
from impact_lab.protocol import HZ


class ScoreTests(unittest.TestCase):
    def test_windows_no_truncation_or_pre_event_tick(self):
        e = np.tile(np.arange(HZ+2, dtype=float), (2, 1))
        mask = np.zeros_like(e, bool)
        mask[0, 1:4] = True
        values, n = windows(e, mask)
        np.testing.assert_equal(n, [2, 0])
        self.assertEqual(values[0], (e[0, 1:-1].mean()+e[0, 2:].mean())/2)
        self.assertEqual(paired([2., 2.])['ci95_mm'], [2., 2.])

    def test_projection_cannot_change_other_times_or_truth(self):
        a = np.array([[[.2, .05, 0], [.25, .05, 1]]])
        p = np.array([[[[-.2, 0.], [.2, 0.]], [[.5, .1], [.5, .1]]]])
        out = project(p, a)
        np.testing.assert_equal(p[0, 1, 0, 0], .5)
        np.testing.assert_equal(out[0, 0], p[0, 0])
        self.assertLessEqual(abs(out).max(), .4)
        self.assertEqual(overlap(out, a), 0.)

    def test_candidates_resampling_and_future_independence(self):
        u = np.random.default_rng(913).normal(size=(2, 25, 4, 9, 4)).astype('f')
        x, y = candidates(u)
        xr, yr = candidates(u[:, ::CADENCE], stride=CADENCE)
        np.testing.assert_allclose(x[:, ::CADENCE], xr, atol=1e-6)
        np.testing.assert_allclose(y[:, ::CADENCE], yr)
        u[:, 13:] *= 1.5
        x2, y2 = candidates(u)
        np.testing.assert_equal(x[:, :13], x2[:, :13])
        np.testing.assert_equal(y[:, :13], y2[:, :13])
        model = {f'{i}.{k}': np.zeros(shape) for i, width, d in ((0, 10, 4), (2, 4, 4), (4, 4, 4))
                 for k, shape in [('weight', (d, width)), ('bias', (d,))]}
        np.testing.assert_allclose(blend(x, y, model), y.astype(float).mean(-2))
