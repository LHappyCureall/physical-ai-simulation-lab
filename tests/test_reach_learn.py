"""Contracts for V36 experience and model-based Bellman updates."""
from collections import defaultdict
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from reach_lab import experience, learn, value
from pose_lab.geometry import CELLS


def scene():
    s = np.zeros((3, 7))
    s[:, 0] = [.465, .58, .61]
    s[:, 1] = [0., .055, -.098]
    s[:, 2] = .116
    s[:, 6] = 1.
    return s, np.array([.59, .006])


class ExperienceTests(unittest.TestCase):
    def test_grouped_split_has_no_cross_policy_leakage(self):
        groups = defaultdict(set)
        layouts = {}
        for key, file in experience.records():
            family, side, item = file.split('/')
            i = int(item[-7:-4])
            group = family, side, i
            self.assertEqual(key, layouts.setdefault(group, key))
            groups[key].add(file)
        self.assertEqual(len(layouts), 36)
        self.assertEqual([len(groups[k]) for k in ('train', 'validation', 'test')], [64, 16, 16])
        for k in groups:
            self.assertEqual({i % 2 for (_, _, i), v in layouts.items() if v == k}, {0, 1})
        with self.assertRaises(ValueError):
            experience.split('dev', 2)

    def test_rewards_use_both_neighbors_and_absorb_prior_breach(self):
        s, goal = scene()
        end = np.tile(s, (4, 1, 1))
        end[:, 0, :2] = goal
        end[1, 1, 0] += .021
        end[2, 2, 1] += .023
        end[3, 0, 1] += .011
        val = experience.reward(end, s, goal, 1, False)
        np.testing.assert_array_equal(val[:, 1], [0., 1., 1., 0.])
        np.testing.assert_array_equal(val[:, 2], [1., 0., 0., 0.])
        self.assertEqual(val[:, 0].argmax(), 0)
        self.assertFalse(experience.reward(end, s, goal, 1, True)[:, 2].any())
        self.assertFalse(experience.reward(end, s, goal, 2, False)[:, 2].any())

    def test_branch_motion_limits_and_diversity(self):
        s, goal = scene()
        u = experience.motions(s, CELLS, goal, 2, np.random.default_rng(37))
        self.assertEqual(u.shape, (experience.BRANCHES, 5))
        xy = u[:, :4].reshape(-1, 2)
        self.assertTrue((xy >= [.30, -.115]).all() and (xy <= [.643, .115]).all())
        dx, dy = (u[:, 2:4]-u[:, :2]).T
        self.assertTrue((dx < 0).any())
        self.assertTrue((abs(dy) > abs(dx)).any())
        self.assertTrue((u[:, 4] > 0).all())

    def test_bootstrap_selects_online_then_reads_delayed_value(self):
        online = torch.tensor([[.1, .8, .3], [.2, .4, .9]])
        lagged = torch.tensor([[.2, .1, .4], [.9, .3, -.2]])
        torch.testing.assert_close(learn.choice(online, lagged), torch.tensor([.1, -.2]))


class CriticTests(unittest.TestCase):
    @staticmethod
    def model():
        w = {'calibration': np.array([.95, .05])}
        rng = np.random.default_rng(21)
        for i, (a, b) in enumerate(zip(value.WIDTHS, value.WIDTHS[1:])):
            w[f'w{i}'] = rng.normal(0., .1, (b, a)).astype('f')
            w[f'b{i}'] = rng.normal(0., .1, b).astype('f')
        return w

    def test_first_action_only_and_quaternion_sign(self):
        s, goal = scene()
        w = self.model()
        u = np.tile([.375, 0., .456, .01, .42], (4, 2, 1))
        path = np.tile(s, (4, 5, 2, 1, 1))
        path[:, 0, 0, 0, 0] += np.linspace(0., .08, len(u))
        q, r = value.infer(w, s, s, goal, 2, u, path)
        self.assertEqual(q.shape, (4,))
        self.assertGreater(float(np.ptp(q)), 0.)
        self.assertTrue((r >= 0).all() and (r <= 1.).all())
        path[:, 1:] = np.nan
        path[:, :, 1] = np.nan
        u[:, 1] = np.nan
        path[..., 3:] *= -1
        np.testing.assert_allclose(value.infer(w, s, s, goal, 2, u, path), (q, r))
        u[1, 0] = np.nan
        with self.assertRaises(ValueError):
            value.infer(w, s, s, goal, 2, u, path)

    def test_calibration_preserves_ranking(self):
        p = np.linspace(.02, .98, 21)
        a, b = learn.calibrate(p, p > .7)
        post = learn.sigmoid(a*learn.logit(p)+b)
        self.assertTrue((np.diff(post) > 0.).all())
        self.assertLess(float(np.mean(post)), .5)

    def test_invalid_checkpoint_is_rejected(self):
        w = self.model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npz'
            np.savez(path, **w)
            value.load(path)
            w['w1'][0, 0] = np.nan
            np.savez(path, **w)
            with self.assertRaises(ValueError):
                value.load(path)
