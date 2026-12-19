"""Causality, physical labels and fitted-Q contracts for V39."""
import unittest

import numpy as np
import torch

from horizon_lab import critic, experience, learn
from horizon_lab.critic_audit import interval


def setup():
    state = np.zeros((3, 7))
    state[:, 0] = [.45, .58, .60]
    state[:, 1] = [0., .06, -.08]
    state[:, 2] = .116
    state[:, 6] = 1.
    action = np.array([.37, .0, .485, .01, .42])
    queues = np.tile(action, (4, 4, 1))
    paths = np.tile(state, (4, 5, 4, 1, 1))
    paths[:, 0, 0, 1, 0] += [0., .016, .020, .024]
    root = experience.ARCHIVE/'horizon/learning'
    return state, np.array([.59, .005]), queues, paths, root


class TestHorizonCritic(unittest.TestCase):
    def test_live_and_archived_single_step_features_agree(self):
        state, goal, queues, paths, root = setup()
        w = critic.load(root/'weights.npz')
        history = [(state, queues[0, 0], state, .08)]
        q, p = critic.infer(w, state, state, goal, 4, queues, paths, history)
        x = critic.features(state, state, goal, 4, queues[:, 0], paths[:, 0, 0], history)
        self.assertEqual(x.shape, (4, critic.WIDTHS[0]))
        np.testing.assert_allclose(critic.prior(x), [-5., -1., 0., 1.])
        np.testing.assert_allclose([q, p], critic.predict(w, x)[:2])
        self.assertTrue(np.all(abs(q) <= critic.BOUND))
        self.assertTrue(np.all((0. <= p) & (p <= 1.)))

    def test_alternative_materials_and_future_commands_do_not_enter_value(self):
        state, goal, queues, paths, root = setup()
        w = critic.load(root/'weights.npz')
        expected = critic.infer(w, state, state, goal, 4, queues, paths, [])
        queues[:, 1:] = np.nan
        paths[:, :, 1:] = np.nan
        paths[:, 1:] = np.nan
        for h in range(1, 5):
            actual = critic.infer(w, state, state, goal, 4, queues[:, :h], paths[:, :, :h], [])
            np.testing.assert_array_equal(expected, actual)
        with self.assertRaises(ValueError):
            critic.infer(w, state, state, goal, 4, queues, paths[:, :, :3], [])

    def test_no_event_masks_event_history_and_preserves_base_inputs(self):
        s, goal, u, p, root = setup()
        before = critic.features(s, s, goal, 4, u[:, 0], p[:, 0, 0], [])
        after = critic.features(s, s, goal, 4, u[:, 0], p[:, 0, 0], [(s, u[0, 0], s, .1)])
        np.testing.assert_array_equal(before[:, :critic.BASE], after[:, :critic.BASE])
        self.assertGreater(np.linalg.norm(before-after), 0.)
        w = critic.load(root/'no_event.npz')
        np.testing.assert_array_equal(critic.predict(w, before), critic.predict(w, after))

    def test_peak_counts_recovery_without_confusing_it_with_contact(self):
        states = np.zeros((5, 3, 13))
        states[1, 2, 0] = .021
        pairs = np.zeros((4, 3, 3))
        pairs[2, 0, 1] = .1
        a, b = experience.labels(states, [0, 2, 4], pairs, np.zeros(2))
        self.assertEqual(a, (0., .021, False, 0.))
        self.assertEqual(b, (0., 0., True, .021))
        self.assertEqual(experience.reward(b[0], b[1], b[3], True)[1:], (False, False))
        self.assertTrue(experience.reward(.010, .020, .020, True)[2])

    def test_double_q_selection_lag_and_padding(self):
        a = torch.tensor([.1, .7, 4.])
        b = torch.tensor([.9, -.2, .99])
        options = torch.tensor([[0, 1, -1], [1, -1, -1]])
        rewards = torch.tensor([0., -.3])
        values = learn.backup(a, b, options, rewards)
        torch.testing.assert_close(values, rewards-.2*learn.GAMMA)

    def test_cross_case_or_holdout_branches_fail_validation(self):
        *_, root = setup()
        with np.load(root/'replay.npz', allow_pickle=False) as archive:
            data = dict(archive)
        learn.validate(data)
        synthetic = np.flatnonzero(data['y'][:, 5])[0]
        data['y'][synthetic, 6] = 2
        with self.assertRaises(ValueError):
            learn.validate(data)
        data['y'][synthetic, 6] = 0
        i = np.flatnonzero(data['successors'][:, 0] >= 0)[0]
        data['successors'][i, 0] = len(data['x'])-1
        with self.assertRaises(ValueError):
            learn.validate(data)

    def test_cluster_resampling_keeps_all_policies(self):
        stats = interval([1., 1., 0.], [0., 0., 0.], [11, 11, 22])
        self.assertEqual(stats['layouts'], 2)
        self.assertAlmostEqual(stats['reduction'], 2./3.)
        self.assertEqual(stats['ci95'], [0., 1.])


if __name__ == '__main__':
    unittest.main()
