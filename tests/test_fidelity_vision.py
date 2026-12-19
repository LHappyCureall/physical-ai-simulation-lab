"""Small offline tests for causal camera hypotheses and disjoint calibration."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL
from pose_lab.score import distance
from fidelity_lab.vision import BRANCHES, bounds, fit, online, uncertainty


class FidelityVisionTests(unittest.TestCase):
    def setUp(self):
        cells = np.array([[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]], float)
        self.layout = [(cells-cells.mean(0))*CELL]*5
        self.s = np.zeros((2, 5, 13))
        self.s[..., 0] = np.linspace(-.24, .24, 5)
        self.s[..., 2] = .15
        self.s[..., 6] = 1.

    def sample(self, hz=5):
        period = 10//hz
        poses = np.repeat(self.s[:, None], 4, axis=1)
        poses[:, :, 0, 1] = np.arange(4)*.012
        poses[:, :, 0, 3:7] = Rotation.from_euler('z', np.arange(4)*12., degrees=True).as_quat()
        starts = np.repeat(poses[..., :7], period, axis=1)
        forecast = starts.copy()
        fraction = np.tile(np.arange(1, period+1)/period, 4)
        forecast[:, :, 0, 1] += fraction*.01
        dr = Rotation.from_euler('z', fraction*10., degrees=True)
        forecast[:, :, 0, 3:7] = (dr*Rotation.from_quat(starts[0, :, 0, 3:7])).as_quat()
        return forecast, starts, poses[:, 1:]

    def test_position_and_rotation_use_only_earlier_observations(self):
        for hz in (1, 5):
            period = 10//hz
            p, hold, u = self.sample(hz)
            out, stats = online(p, hold, u, self.layout, hz)
            np.testing.assert_array_equal(out[:, :period], p[:, :period])
            np.testing.assert_array_equal(out[:, :, 1:], p[:, :, 1:])
            mm, deg = distance(out, p)
            for field in (mm, deg):
                self.assertAlmostEqual(field[0, 2*period-1, 0], .7)
                self.assertAlmostEqual(field[0, period, 0], .7/period)
            self.assertEqual(stats['changed_body_frames'], 6*period)
            self.assertEqual(stats['body_resets'], 0)
            self.assertGreater(out[0, 2*period-1, 0, 1], p[0, 2*period-1, 0, 1])
            u[:, 1:, :, 0] += .2
            changed, _ = online(p, hold, u, self.layout, hz)
            np.testing.assert_array_equal(changed[:, :2*period], out[:, :2*period])
            np.testing.assert_array_equal(changed[:, 2*period:], p[:, 2*period:])

    def test_lost_world_skips_reacquisition_residual(self):
        p, hold, u = self.sample()
        expected, _ = online(p, hold, u, self.layout, 5)
        u[0, 1, 2] = np.nan
        out, stats = online(p, hold, u, self.layout, 5)
        self.assertEqual(stats['lost_bursts'], 1)
        np.testing.assert_array_equal(out[0, :4], expected[0, :4])
        np.testing.assert_array_equal(out[0, 4:], p[0, 4:])
        np.testing.assert_array_equal(out[1], expected[1])

    def test_large_prediction_resets_from_current_step_only(self):
        p, hold, u = self.sample()
        expected, _ = online(p, hold, u, self.layout, 5)
        p[0, 3, 0, 0] += .1
        out, stats = online(p, hold, u, self.layout, 5)
        self.assertEqual(stats['body_resets'], 1)
        np.testing.assert_array_equal(out[0, :3], expected[0, :3])
        np.testing.assert_array_equal(out[0, 3:6], p[0, 3:6])
        np.testing.assert_array_equal(out[1], expected[1])

    def test_static_cap_and_quaternion_sign(self):
        p, hold, u = self.sample()
        p[:, 2:4] = hold[:, 2:4]
        expected, _ = online(p, hold, u, self.layout, 5)
        np.testing.assert_array_equal(expected[:, 2:4], p[:, 2:4])
        u[..., 3:7] *= -1.
        out, _ = online(p, hold, u, self.layout, 5)
        np.testing.assert_allclose(out, expected)

    def members(self):
        baseline = np.repeat(self.s[:, None, :, :7], 40, axis=1)
        p = {}
        for hz in (1, 5):
            for k in (*BRANCHES, 'ensemble', 'online', 'hold'):
                p[f'{k}_{hz}hz'] = baseline.copy()
                if k != 'hold':
                    p[f'{k}_{hz}hz'][:, 20:, :, 1] += .01
        return p

    def test_coverage_counts_and_separate_calibration_strata(self):
        p = self.members()
        cal_truth = p['ensemble_5hz'].copy()
        cal_truth[..., 1] += .001
        cal_truth[:, 20:, :, 1] += .01
        calibration = fit(p, cal_truth)
        upper, active = bounds(p, calibration)
        radius = upper['online_5hz'][..., 0]
        np.testing.assert_allclose(radius[:, :20], 1.)
        np.testing.assert_allclose(radius[:, 20:], 11.)
        test_truth = p['ensemble_5hz'].copy()
        test_truth[:, :20, :, 1] += .01
        replay = dict(upper=upper, active=active, predictions=p, calibration=calibration,
                      cal_sha='cal', cal_camera_sha='cam')
        metrics = uncertainty(replay, test_truth, (np.array([0]), np.array([20])))
        self.assertEqual(metrics['calibration_split'], 's31five')
        self.assertEqual(metrics['hypotheses'], list(BRANCHES))
        row = metrics['methods']['online_5hz']['xyz_mm']
        self.assertEqual(row['count'], 400)
        self.assertEqual(row['repeat']['count'], 50)
        self.assertEqual(row['repeat']['coverage'], 1.)
        self.assertEqual(row['coverage'], .5)
        self.assertEqual(row['quiet']['coverage'], 0.)
        self.assertEqual(row['active']['coverage'], 1.)


if __name__ == '__main__':
    unittest.main()
