"""Small offline tests for causal camera hypotheses and disjoint calibration."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL
from pose_lab.score import distance
from shooting_lab.vision import (BRANCHES, _disjoint, _quantile, average, bounds,
                                 fit, refreshed, scales, uncertainty)


class ShootingVisionTests(unittest.TestCase):
    def setUp(self):
        cells = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]], float)
        self.layout = [(cells-cells.mean(0))*CELL]*5
        self.s = np.zeros((2, 5, 13))
        self.s[..., 0] = np.linspace(-.24, .24, 5)
        self.s[..., 2] = .15
        self.s[..., 6] = 1.
        self.u = np.repeat(self.s[:, None], 2, axis=1)
        self.z = np.zeros((2, 5, 8))

    def predict(self, hz):
        def forecast(s, f, layout, w, z, mode):
            self.assertEqual(mode, 'adaptive')
            p = np.repeat(s[:, None, :, :7], f.shape[1]//12, axis=1)
            p[..., 1] += np.arange(1, p.shape[1]+1)[None, :, None]*w+s[:, None, :, 8]*.01
            return p

        adjusted = self.u.copy()
        adjusted[0, 0, 0, 8] += .8
        adjusted[:, 1, :, 8] += .2
        commands = np.zeros((2, 3*(120//hz), 5, 3))
        fake = types.SimpleNamespace(forecast=forecast)
        with patch.dict(sys.modules, {'coupled_lab.model': fake}):
            return refreshed(self.s, commands, self.layout, .002, .001, self.z, self.u, adjusted, hz)

    def test_gate_uses_correct_checkpoint_only_after_boundary(self):
        p = self.predict(5)
        self.assertEqual(set(p), {*BRANCHES, 'hold', 'ensemble'})
        for plain, gated in [('v29_raw', 'v29_feedback'), ('raw', 'feedback')]:
            np.testing.assert_array_equal(p[plain][:, :2], p[gated][:, :2])
            self.assertAlmostEqual(p[gated][0, 2, 0, 1]-p[plain][0, 2, 0, 1], .008)
        self.assertAlmostEqual(p['ensemble'][0, 2, 0, 1], .0055)
        self.u[:, 1, :, 1] += .1
        changed = self.predict(5)
        for key in p:
            np.testing.assert_array_equal(p[key][:, :4], changed[key][:, :4])

    def test_rejected_camera_keeps_every_forecast_running(self):
        self.u[0, 0, 3] = np.nan
        p = self.predict(1)
        np.testing.assert_allclose(p['feedback'][0, :20, 0, 1], np.arange(1, 21)*.002)
        np.testing.assert_allclose(p['v29_raw'][0, :20, 0, 1], np.arange(1, 21)*.001)
        self.assertAlmostEqual(p['v29_feedback'][0, 20, 0, 1], .003)

    def test_quaternion_sign_and_floor(self):
        p = self.s[..., :7].copy()
        p[..., 2] = .01
        q = p.copy()
        p[..., 3:] = Rotation.from_euler('z', 170., degrees=True).as_quat()
        q[..., 3:] = -Rotation.from_euler('z', -170., degrees=True).as_quat()
        mixture = average([p, q], self.layout)
        np.testing.assert_allclose(distance(p, mixture)[1], 10.)
        self.assertGreater(mixture[..., 2].min(), .11)

    def members(self):
        baseline = np.repeat(self.s[:, None, :, :7], 40, axis=1)
        p = {}
        for hz in (1, 5):
            for k in (*BRANCHES, 'ensemble', 'hold'):
                p[f'{k}_{hz}hz'] = baseline.copy()
                if k != 'hold':
                    p[f'{k}_{hz}hz'][:, 20:, :, 1] += .01
        return p

    def test_scale_uses_current_spread_without_future_targets(self):
        p = self.members()
        first, mask = scales(p, 5)
        self.assertEqual(mask.sum(), 200)
        p['raw_5hz'][:, 15:, :, 1] += .02
        altered, _ = scales(p, 5)
        np.testing.assert_array_equal(first[:, :, :15], altered[:, :, :15])
        self.assertTrue(np.all(altered[0, :, 15:] > first[0, :, 15:]))
        np.testing.assert_array_equal(first[1], altered[1])

    def test_coverage_counts_and_separate_calibration_strata(self):
        p = self.members()
        cal_truth = p['ensemble_5hz'].copy()
        cal_truth[..., 1] += .001
        cal_truth[:, 20:, :, 1] += .01
        calibration = fit(p, cal_truth)
        upper, active = bounds(p, calibration)
        radius = upper['ensemble_5hz'][..., 0]
        np.testing.assert_allclose(radius[:, :20], 1.)
        np.testing.assert_allclose(radius[:, 20:], 11.)
        test_truth = p['ensemble_5hz'].copy()
        test_truth[:, :20, :, 1] += .01
        replay = dict(upper=upper, active=active, predictions=p, calibration=calibration,
                      cal_sha='cal', cal_camera_sha='cam')
        metrics = uncertainty(replay, test_truth, (np.array([0]), np.array([20])))
        row = metrics['methods']['ensemble_5hz']['xyz_mm']
        self.assertEqual(row['count'], 400)
        self.assertEqual(row['repeat']['count'], 50)
        self.assertEqual(row['repeat']['coverage'], 1.)
        self.assertEqual(row['coverage'], .5)
        self.assertEqual(row['quiet']['coverage'], 0.)
        self.assertEqual(row['active']['coverage'], 1.)
        self.assertEqual(_quantile(np.arange(100)), 90)

    def test_overlap_rejected_even_if_archive_was_renamed(self):
        first = dict(sha='a', camera_sha='b', initial=self.s[:1])
        second = dict(sha='c', camera_sha='d', initial=self.s[1:].copy())
        with self.assertRaises(ValueError):
            _disjoint(first, second)
        second['initial'][..., 0] += .001
        _disjoint(first, second)
        second['camera_sha'] = first['camera_sha']
        with self.assertRaises(ValueError):
            _disjoint(first, second)


if __name__ == '__main__':
    unittest.main()
