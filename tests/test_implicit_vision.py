"""Causality, ablation and missed-observation tests without Kit or torch."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from implicit_lab.vision import blend, gains, refreshed
from pose_lab.geometry import CELL, FLOOR, HEIGHT, HZ
from pose_lab.representation import STRIDE
from pose_lab.score import distance, penetration


class ImplicitVisionTests(unittest.TestCase):
    def setUp(self):
        grid = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]], float)
        self.layout = [(grid-grid.mean(0))*CELL]*5
        self.s = np.zeros((2, 5, 13))
        self.s[..., 0] = np.linspace(-.24, .24, 5)
        self.s[..., 6] = 1.
        self.s[..., 2] = FLOOR+HEIGHT/2
        self.z = np.zeros((2, 5, 8))
        self.a = np.repeat(self.s[:, None, :, :7], 6, axis=1)
        self.updates = np.repeat(self.s[:, None], 2, axis=1)
        self.available = np.ones((2, 6), bool)

    def test_weight_changes_after_measurement_and_by_modality(self):
        b = self.a.copy()
        b[0, :, 2, 1] = .03
        b[0, :, 2, 3:] = Rotation.from_euler('x', 1.).as_quat()
        self.updates[0, 0, 2, 1] = .03
        self.updates[0, 1] = np.nan
        w, events = gains(self.a, b, self.updates, self.available, 2)
        self.assertEqual(events, 3)
        np.testing.assert_array_equal(w[:, :2], .5)
        np.testing.assert_array_equal(w[1], .5)
        np.testing.assert_array_equal(w[0, :, [0, 1, 3, 4]], .5)
        self.assertGreater(w[0, 2, 2, 0], .6)
        self.assertLess(w[0, 2, 2, 1], .4)
        np.testing.assert_array_equal(w[0, 2:4], w[0, 4:6])

    def test_short_arc_and_independent_position_gain(self):
        b = self.a.copy()
        b[..., 1] = .1
        b[..., 2] = .08
        self.a[..., 3:] = Rotation.from_euler('z', 170., degrees=True).as_quat()
        b[..., 3:] = Rotation.from_euler('z', -170., degrees=True).as_quat()
        gain = np.broadcast_to([.25, .5], b.shape[:-1]+(2,))
        p = blend(self.a, b, gain, self.layout)
        np.testing.assert_allclose(p[..., 1], .025)
        np.testing.assert_allclose(distance(p, self.a)[1], 10.)
        self.assertLess(penetration(p, self.layout)['peak_mm'], 1.e-6)
        b[..., 3:] *= -1
        dx, da = distance(p, blend(self.a, b, gain, self.layout))
        self.assertLess(dx.max()+da.max(), 1.e-9)

    def run_methods(self, u, hz):
        def predictor(state, force, layout, w, z, mode=None):
            if w == 'new':
                self.assertEqual(mode, 'adaptive')
                self.assertLessEqual(force.shape[1], HZ)
            out = np.repeat(state[:, None, :, :7], force.shape[1]//STRIDE, axis=1)
            if w == 'new':
                out[..., 1] += .01
            return out

        module = types.SimpleNamespace(forecast=predictor)
        f = np.zeros((2, (u.shape[1]+1)*(HZ//hz), 5, 3))
        with patch.dict(sys.modules, {'implicit_lab.model': module, 'recursive_lab.model': module}):
            return refreshed(self.s, f, self.layout, 'new', 'old', self.z, u, hz)

    def test_1hz_drop_uses_legacy_until_new_burst(self):
        self.updates[0, 0, 4] = np.nan
        self.updates[0, 1, :, 1] = .13
        methods, w, info = self.run_methods(self.updates, 1)
        self.assertEqual(info['fallback_frames'], 10)
        self.assertEqual(info['paired_updates'], 2)
        np.testing.assert_array_equal(w[0, 10:20], 0.)
        np.testing.assert_array_equal(w[0, 20:], .5)
        np.testing.assert_allclose(methods['raw'][0, 20:, :, 1], .14)
        for name in ('feedback', 'equal', 'corrected'):
            dx, da = distance(methods[name][0, 10:20], methods['v24_feedback'][0, 10:20])
            self.assertLess(dx.max()+da.max(), 1.e-9)

    def test_future_observations_cannot_change_scored_boundary(self):
        before, weights, _ = self.run_methods(self.updates, 5)
        self.updates[0, 1, :, 1] = .2
        after, changed, _ = self.run_methods(self.updates, 5)
        self.assertEqual(set(after), {'v24_feedback', 'hold', 'raw', 'corrected', 'equal', 'feedback'})
        np.testing.assert_array_equal(weights[:, :4], changed[:, :4])
        for name in after:
            np.testing.assert_array_equal(before[name][:, :4], after[name][:, :4])
            self.assertGreater(after[name][0, 4, 0, 1], .19)


if __name__ == '__main__':
    unittest.main()
