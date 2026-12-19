"""CPU tests for the V34 one-step paddle comparison."""
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from fidelity_lab.paddle import METHODS, _agreement, _compare, _errors, _native, _pose, _solver


class FidelityPaddleTests(unittest.TestCase):
    def setUp(self):
        self.s = np.zeros((3, 3, 13))
        self.s[..., 2] = .1161
        self.s[..., 6] = 1.
        self.truth = self.s[..., :7].copy()

    def test_angles_and_spatial_displacement_are_distinct(self):
        p = self.truth.copy()
        p[0, 0, :3] += [.003, .004, .012]
        p[0, 1, 0] += .006
        p[0, 2, 1] += .010
        p[0, 0, 3:] = Rotation.from_euler('x', 35., degrees=True).as_quat()
        p[0, 1, 3:] = -Rotation.from_euler('z', -179., degrees=True).as_quat()
        self.truth[0, 1, 3:] = Rotation.from_euler('z', 179., degrees=True).as_quat()
        row = _errors(p, self.truth)
        self.assertAlmostEqual(row['target_mm'][0], 5.)
        self.assertAlmostEqual(row['target_xyz_mm'][0], 13.)
        self.assertAlmostEqual(row['neighbor_mm'][0], 8.)
        self.assertAlmostEqual(row['joint_mm'][0], 7.)
        self.assertAlmostEqual(row['target_deg'][0], 0.)
        self.assertAlmostEqual(row['target_rotation_deg'][0], 35.)
        self.assertAlmostEqual(row['neighbor_deg'][0], 1.)
        self.assertAlmostEqual(row['joint_rotation_deg'][0], 37./3.)

    def test_reduced_model_retains_start_height(self):
        p = np.zeros((3, 3, 3))
        p[:, :, 0] = .014
        p[0, 0, 2] = 2.*np.pi
        out = _pose(p, self.s)
        np.testing.assert_array_equal(out[..., 2], self.s[..., 2])
        np.testing.assert_array_equal(out[..., :2], p[..., :2])
        np.testing.assert_allclose(_errors(out, self.truth)['target_deg'], 0., atol=1.e-6)
        q = out.copy()
        q[..., 3:] *= -1
        self.assertAlmostEqual(_agreement(out, q)['max_rotation_deg'], 0.)

    def test_native_central_material_and_single_action(self):
        verifier = Mock()
        verifier.predict.side_effect = [(p[None, None, None], {'index': i})
                                        for i, p in enumerate(self.truth)]
        commands = np.arange(15).reshape(3, 5)
        points = np.arange(360).reshape(3, 5, 3, 8)
        layout = object()
        out, solver = _native(verifier, self.s, commands, layout, points)
        np.testing.assert_array_equal(out, self.truth)
        self.assertEqual(len(solver), 3)
        for i, (args, kwargs) in enumerate(verifier.predict.call_args_list):
            np.testing.assert_array_equal(args[0], self.truth[i])
            np.testing.assert_array_equal(args[1], commands[i, None, None])
            self.assertIs(args[2], layout)
            np.testing.assert_array_equal(args[3], points[i, :1])
            self.assertEqual(kwargs, {'adaptive': True})
        self.s[0, 0, 7] = .1
        with self.assertRaises(ValueError):
            _native(verifier, self.s, commands, layout, points)

    def test_native_solver_counts(self):
        row = dict(ticks=60, newton=75, pcg=140, blocks=35, diagonal=40,
                   fallback=3, unconverged=2, peak_residual=.0004)
        scores = _solver([row, dict(row, peak_residual=.0003)])
        self.assertEqual(scores['ticks'], 120)
        self.assertEqual(scores['blocks'], 70)
        self.assertEqual(scores['peak_residual'], .0004)
        with self.assertRaises(ValueError):
            _solver([row, dict(row, ticks=59)])
        with self.assertRaises(ValueError):
            _solver([dict(row, diagonal=35)])

    def test_paired_world_direction_and_contact_means(self):
        preds = {k: self.truth.copy() for k in METHODS}
        preds['v31'][:, 0, 0] = [.03, .01, .05]
        preds['v33'][:, 0, 0] = [.01, .02, .02]
        hit = np.array([True, False, True])
        methods, diff = _compare(preds, self.truth, hit)
        self.assertEqual(len(diff), 6)
        self.assertAlmostEqual(methods['v31']['contact_target_mm'], 40.)
        self.assertAlmostEqual(methods['v33']['contact_joint_mm'], 5.)
        row = diff['v31_vs_v33']
        self.assertEqual(row['target_mm']['worlds'], 3)
        self.assertEqual(row['target_mm']['better'], 2)
        self.assertEqual(row['contact_target_mm']['worlds'], 2)
        self.assertAlmostEqual(row['contact_target_mm']['mean'], 25.)
        self.assertGreater(row['contact_target_mm']['ci95'][0], 0.)

    def test_invalid_rotation_is_not_silently_normalized(self):
        p = self.truth.copy()
        p[0, 0, 6] = .1
        with self.assertRaises(ValueError):
            _errors(p, self.truth)


if __name__ == '__main__':
    unittest.main()
