"""Tests for the V43 acquisition value function and held-out replay boundaries."""
import unittest

import numpy as np

from horizon_lab.long_visual_inputs import segments
from refine_lab.long_schedule import assign, counts
from steer_lab.long_inputs import TEST, intervals
from steer_lab.long_study import TRAIN
from steer_lab.long_value import fit, preview, score, target


def path():
    rng = np.random.default_rng(19)
    a = rng.normal(size=(8, 20, 5, 7))
    a[..., :3] *= .07
    a[..., 3:] /= np.linalg.norm(a[..., 3:], axis=-1, keepdims=True)
    b = a.copy()
    b[3, 4:, :, :2] += .022
    return dict(v31_1=a, full_1=b)


class Value(unittest.TestCase):
    def test_only_current_second_and_no_fast_frames(self):
        p = path()
        old = preview(p)
        self.assertEqual(old.shape, (8, 2, 16))
        p['v31_1'][:, 10:, :, :3] += .02
        p['full_5'] = np.full_like(p['v31_1'], np.nan)
        new = preview(p)
        np.testing.assert_array_equal(old[:, 0], new[:, 0])
        self.assertGreater(abs(old[:, 1]-new[:, 1]).max(), .01)
        with self.assertRaises(ValueError):
            preview({k: v[:, :-1] for k, v in p.items()})

    def test_sign_and_object_order_independence(self):
        p = path()
        old = preview(p)
        for k in p:
            p[k] = p[k][:, :, ::-1]
        p['full_1'][:, ::2, :, 3:] *= -1
        np.testing.assert_allclose(preview(p), old, atol=1.e-12)

    def test_benefit_can_be_negative(self):
        slow = np.zeros((8, 20, 5))
        fast = np.ones_like(slow)
        slow[:, :10] = 2.
        x = target(slow, fast)
        np.testing.assert_allclose(x[:, 0], np.arcsinh(1.))
        np.testing.assert_allclose(x[:, 1], -np.arcsinh(1.))

    def test_lost_common_observation_cannot_change_fit(self):
        p = preview(path())
        enabled = np.ones((8, 2), bool)
        enabled[4, 1] = False
        row = dict(x=p, enabled=enabled, slow=np.ones((8, 20, 5)), fast=np.zeros((8, 20, 5)))
        first = fit([row])
        self.assertEqual(first['count'], 15)
        row['fast'][4, 10:] += 43.
        row['x'][4, 1] = 300.
        second = fit([row])
        self.assertEqual(first, second)
        self.assertTrue(np.isfinite(score(first, p)).all())

    def test_prediction_budget_and_dead_stream(self):
        updates = np.zeros((8, 89, 5, 13))
        updates[2, 4, 2, 7] = np.nan
        valid = np.c_[np.ones(8, bool), np.isfinite(updates[:, 4::5]).all((2, 3))]
        priority = np.zeros((1, 8, 18))
        priority[0, 2, 1] = -1.
        selection = assign(priority, valid)[0]
        self.assertTrue(selection[2, 1])
        n = counts(selection, updates)
        self.assertEqual(n['scheduled'], 424)
        self.assertEqual(n['accepted'], 423)

    def test_intervals_consistent_even_with_missing_camera_frames(self):
        rng = np.random.default_rng(2309)
        inputs = (rng.normal(size=(8, 5, 13)), rng.normal(size=(8, 2880, 5, 3)),
                  rng.normal(size=(8, 5, 8)))
        updates = rng.normal(size=(8, 119, 5, 13))
        updates[0, 4:10] = np.nan
        for hz in [1, 5]:
            a, b = list(intervals(inputs, updates, hz)), list(segments(*inputs, updates, hz))
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                for lhs, rhs in zip(x[:3]+x[3], y[:3]+y[3]):
                    np.testing.assert_array_equal(lhs, rhs)

    def test_non_overlapping_holdouts(self):
        self.assertEqual((len(TRAIN), len(TEST)), (4, 3))
        self.assertFalse(set(TRAIN).intersection(TEST))


if __name__ == '__main__':
    unittest.main()
