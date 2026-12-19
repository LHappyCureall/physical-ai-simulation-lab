"""Numerical, memory-boundary and causal checks for the V34 controller."""
from pathlib import Path
import shutil
import unittest

import numpy as np

from fidelity_lab.native import Verifier
from fidelity_lab.planner import innovation, shortlist, refit
from pose_lab.geometry import CELLS


WEIGHTS = Path(__file__).resolve().parents[1]/'reference/fidelity/model/weights.npz'


def inputs():
    s = np.zeros((3, 7))
    s[:, 0] = [.38, .45, .535]
    s[:, 2] = .1161
    s[:, 6] = 1.
    q = np.tile([.294, .002, .40, .005, .46], (2, 2, 1))
    q[:, 1, [0, 2]] += .05
    return s, q, np.zeros((2, 3, 8))


@unittest.skipUnless(shutil.which('g++'), 'Native verification requires g++')
class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Verifier(WEIGHTS, workers=2)

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def test_collision_uses_both_scalings_and_matches_diagonal(self):
        s, q, z = inputs()
        a, stats = self.model.predict(s, q, CELLS, z)
        d, fixed = self.model.predict(s, q, CELLS, z, adaptive=False)
        self.assertEqual(fixed['blocks'], 0)
        self.assertEqual(stats['ticks'], 480)
        self.assertLess(stats['pcg'], fixed['pcg'])
        for key in ('diagonal', 'blocks'):
            self.assertGreater(stats[key], 0)
        self.assertEqual(stats['blocks']+stats['diagonal'], stats['newton'])
        self.assertEqual(stats['unconverged'], 0)
        self.assertLess(stats['peak_residual'], 1.e-5)
        np.testing.assert_array_equal(a[0], a[1])
        np.testing.assert_allclose(np.linalg.norm(a[..., 3:], axis=-1), 1., atol=1.e-12)
        self.assertGreater(a[0, 0, 0, 1, 0]-s[1, 0], .01)
        np.testing.assert_allclose(a[:, :, 0, :, :3], d[:, :, 0, :, :3], atol=2.e-5)

    def test_settled_restart_and_stationary_limit(self):
        s, q, z = inputs()
        q = q[:1]
        z = z[:1]
        whole, _ = self.model.predict(s, q, CELLS, z)
        suffix, _ = self.model.predict(whole[0, 0, 0], q[:, 1:], CELLS, z)
        np.testing.assert_allclose(whole[:, :, 1:], suffix, atol=1.e-6)
        q[:, :, [1, 3]] += .20
        s[:, 0] = [.38, .51, .64]
        idle, stats = self.model.predict(s, q, CELLS, z)
        self.assertEqual(stats['newton'], 0)
        np.testing.assert_allclose(idle[0, 0, -1], s, atol=1.e-12)

    def test_native_input_bounds(self):
        s, q, z = inputs()
        with self.assertRaises(ValueError):
            self.model.predict(s, q, [np.zeros((8, 2))]*3, z)
        with self.assertRaises(ValueError):
            self.model.predict(s, q, CELLS, z[:, :-1])
        with self.assertRaises(ValueError):
            self.model.predict(s, q, CELLS, z*np.nan)
        q[..., -1] = 0.
        with self.assertRaises(ValueError):
            self.model.predict(s, q, CELLS, z)


class PolicyTests(unittest.TestCase):
    def test_refit_uses_nominal_endpoint_and_respects_workspace(self):
        s, q, _ = inputs()
        q = np.repeat(q[:1, :1], 6, axis=0)
        q[:, 0, 0] = .31
        q[:, 0, 1] = .111
        raw = np.tile(s, (6, 5, 1, 1, 1))
        raw[:, 1:, 0, 0, 0] += .2
        bias = np.zeros((3, 2))
        bias[0, 0] = .004
        extra = refit(q, raw, s[0, :2]+[.01, .02], bias)
        self.assertEqual(extra.shape, (18, 1, 5))
        np.testing.assert_allclose(extra[:, 0, 2], .406)
        self.assertLessEqual(np.abs(extra[..., [1, 3]]).max(), .115)
        self.assertLessEqual(np.abs(extra[..., 1]-extra[..., 3]).max(), .030000001)

    def test_clipped_previous_innovation(self):
        s, _, _ = inputs()
        np.testing.assert_array_equal(innovation(s, None), 0.)
        np.testing.assert_array_equal(innovation(s, {'predicted': [s]}), 0.)
        obs = s.copy()
        obs[:, 0] += [.02, -.01, .05]
        actual = innovation(obs, {'review': {}, 'predicted': [s]})
        np.testing.assert_allclose(actual, [[.006, 0.], [-.004, 0.], [0., 0.]])

    def test_unique_and_keeps_screen_leaders_under_ties(self):
        q = np.zeros((32, 1, 5))
        cost = np.zeros(32)
        proposal = dict(coupled=dict(queues=q, objective_m=cost, target_m=cost,
                                     cvar_m=cost, selected=3, target_index=6),
                        shooting=dict(initial_index=3))
        ids = shortlist(proposal)
        self.assertEqual(ids[:2], [3, 6])
        self.assertEqual(len(set(ids)), 6)
        self.assertEqual(ids, shortlist(proposal))
        wide = shortlist(proposal, 'wide')
        self.assertEqual(wide[:6], ids)
        self.assertEqual(len(set(wide)), 24)
        proposal['coupled']['queues'] = np.repeat(q, 2, axis=1)
        self.assertEqual(len(set(shortlist(proposal, 'wide'))), 12)
