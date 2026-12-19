"""Small CPU checks for the independent endpoint scorer and its probe boundary."""
import unittest
from unittest.mock import patch

import numpy as np

from shooting_lab.paddle import METHODS, _calibration, _compare, _errors, _inputs


class PaddleChecks(unittest.TestCase):
    def test_grid_receives_only_prior_probe_observations(self):
        w = 2
        state = np.zeros((w, 3, 13))
        state[..., 6] = 1.
        pre = np.repeat(state[:, None], 121, axis=1)
        pre[:, -1, 0, 0] = [.012, .025]
        probe = np.full((w, 5), .1)
        push = np.zeros((w, 120, 3))
        push[:, 20, 0] = [.07, .12]
        # Access to any hidden property, main rollout, or impulse would fail.
        inputs = dict(state0=state, ids=np.tile([1, 2, 3], (w, 1)), cmd=np.zeros((w, 5)),
                      probe_state=pre, probe_cmd=probe, probe_push=push)
        observations = []

        def identify(history, layout, encoder):
            self.assertEqual(len(history), 1)
            self.assertEqual(len(layout), 3)
            observations.append(history[0])
            return np.zeros((1, 3, 8)), np.full(49, 1./49)

        with patch('shooting_lab.paddle.update', side_effect=identify):
            _, _, _, points = _inputs(inputs, {})
        self.assertEqual(points.shape, (2, 5, 3, 8))
        np.testing.assert_allclose(points[:, 0, 0, :2], 0., atol=1.e-6)
        self.assertGreater(np.ptp(points[0, :, 0, 0]), .1)
        for i, (start, command, endpoint, impulse) in enumerate(observations):
            np.testing.assert_array_equal(start, pre[i, 0, :, :7])
            np.testing.assert_array_equal(command, probe[i])
            np.testing.assert_array_equal(endpoint, pre[i, -1, :, :7])
            self.assertEqual(impulse, push[i].sum())

    def test_wrapped_target_yaw_and_mean_neighbor_distance(self):
        truth, p = np.zeros((2, 1, 3, 3))
        truth[0, 0, 2] = np.deg2rad(179.)
        p[0, 0, 2] = np.deg2rad(-179.)
        p[0, :, :2] = [[.003, .004], [0., .004], [.010, 0.]]
        errors = _errors(p, truth)
        self.assertAlmostEqual(errors['target_mm'][0], 5.)
        self.assertAlmostEqual(errors['target_deg'][0], 2.)
        self.assertAlmostEqual(errors['neighbor_mm'][0], 7.)

    def test_radii_score_contacts_without_discarding_misses(self):
        errors = np.array([8., 7., 11., 30.])
        radii = np.array([7., 7., 12., 18.])
        hit = np.array([False, False, True, True])
        row = _calibration(errors, radii, 9., hit)
        self.assertEqual(row['coverage'], .5)
        self.assertEqual(row['constant_coverage'], .5)
        self.assertEqual(row['mean_upper_mm'], 11.)
        self.assertEqual(row['contact']['coverage'], .5)
        self.assertEqual(row['contact']['constant_coverage'], 0.)
        self.assertEqual(row['contact']['mean_upper_mm'], 15.)

    def test_paired_world_counts_and_direction(self):
        truth = np.zeros((3, 3, 3))
        p = {name: truth.copy() for name in METHODS}
        p['sim'][:, 0, 0] = [.04, .02, .03]
        p['push'][:, 0, 0] = [.01, .03, .01]
        hit = np.array([True, False, True])
        rows, diff = _compare(p, {}, truth, hit)
        self.assertAlmostEqual(rows['sim']['contact_target_mm'], 35.)
        self.assertEqual(len(diff), 6)
        hold = diff['sim_vs_push']
        self.assertEqual(hold['target_mm']['worlds'], 3)
        self.assertEqual(hold['target_mm']['better'], 2)
        self.assertEqual(hold['contact_target_mm']['worlds'], 2)
        self.assertAlmostEqual(hold['contact_target_mm']['mean'], 25.)
        self.assertGreater(hold['contact_target_mm']['ci95'][0], 0.)


if __name__ == '__main__':
    unittest.main()
