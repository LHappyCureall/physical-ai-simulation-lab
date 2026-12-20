"""V41 replay partitions, causal correction and same-command transfer."""
import unittest

import numpy as np

from pose_lab.audit import read
from reach_lab import residual
from refine_lab import correct, learn, learn_transfer


class TestRefineLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = correct.DEFAULT.parent
        cls.model = correct.load()
        with np.load(cls.root/'replay.npz', allow_pickle=False) as z:
            cls.data = dict(z)

    def example(self):
        z = self.data
        return (z['start'][0], np.tile(z['command'][:8, None], (1, 4, 1)),
                np.tile(z['prediction'][:8, None, None], (1, 5, 4, 1, 1)))

    def test_archive_partitions_preserve_all_policies_on_each_reset(self):
        episodes = read(self.root/'episodes.json')
        seen = {}
        for i,r in enumerate(episodes):
            group = learn.PARTS.index(r['part'])
            self.assertEqual(seen.setdefault(r['layout'], group), group)
            ix = self.data['episode'] == i
            self.assertTrue(np.all(self.data['part'][ix] == group))
            self.assertTrue(np.all(self.data['failed'][ix] == (not r['success'])))
            np.testing.assert_array_equal(self.data['stroke'][ix], np.arange(1, r['strokes']))
        np.testing.assert_array_equal(np.bincount(list(seen.values())), [92, 16, 12])
        np.testing.assert_array_equal(np.bincount(self.data['part']), [420, 54, 76])

    def test_priority_is_bounded_and_rejects_validation_labels(self):
        z = learn.take(self.data, 0)
        _, _, u, v = learn.inputs(z)
        y = learn.targets(z, u, v)
        hard, base = (learn.weights(z, y, flag) for flag in [True, False])
        self.assertGreater(hard@z['failed'], base@z['failed'])
        self.assertGreater(hard@z['repeated'], base@z['repeated'])
        self.assertLessEqual(hard.max()/hard.min(), 4.1+1.e-8)
        self.assertAlmostEqual(hard.sum(), 1.)
        with self.assertRaises(ValueError):
            learn.weights(self.data, y, True)

    def test_policy_batch_matches_training_and_carries_one_innovation(self):
        s, u, p = self.example()
        backup = p.copy()
        u_before = u.copy()
        result = correct.apply(self.model, s, None, None, u, p, None)
        expected = correct.update(self.model, np.tile(s[None], (len(p), 1, 1)),
                                  u[:, 0], p[:, 0, 0])
        for t in range(p.shape[2]):
            np.testing.assert_allclose(result[:, 0, t, 0], residual.apply(p[:, 0, t, 0], expected))
        np.testing.assert_array_equal(result[..., 1:, :], p[..., 1:, :])
        np.testing.assert_allclose(np.linalg.norm(result[..., 3:], axis=-1),
                                   np.linalg.norm(p[..., 3:], axis=-1), atol=1.e-12)
        np.testing.assert_array_equal(p, backup)
        np.testing.assert_array_equal(u, u_before)

    def test_first_forecast_is_independent_of_other_lanes_and_later_steps(self):
        s, u, p = self.example()
        baseline = correct.apply(self.model, s, s, None, u, p, None)
        p[:, 1:, :, :, 0] += .04
        p[:, :, 1:, :, 0] -= .05
        u[:, 1:, 1] += .025
        changed = correct.apply(self.model, s, None, np.ones(2), u, p, None)
        one = correct.apply(self.model, s, None, None, u[:, :1], p[:, :1, :1], None)
        np.testing.assert_array_equal(changed[:, 0, 0], baseline[:, 0, 0])
        np.testing.assert_allclose(changed[:, 0, 0], one[:, 0, 0], atol=1.e-14)

    def test_frozen_target_has_no_innovation_and_bad_commands_fail(self):
        s, u, p = self.example()
        p[..., 0, :] = s[0]
        np.testing.assert_array_equal(correct.apply(self.model, s, None, None, u, p, None), p)
        with self.assertRaises(ValueError):
            correct.apply(self.model, s, None, None, u, p[:, :, :-1], None)
        u[1, 0, 4] = 0.
        with self.assertRaises(ValueError):
            correct.apply(self.model, s, None, None, u, p, None)

    def test_metrics_ignore_quaternion_sign_and_never_train_on_truth_at_inference(self):
        z = learn.take(self.data, 2)
        before = learn.errors(z, self.model)
        f = learn.inputs(z)
        z['target'][:, 3:] *= -1.
        z['failed'][:] = False
        z['repeated'][:] = False
        for a,b in zip(f, learn.inputs(z)):
            np.testing.assert_array_equal(a,b)
        after = learn.errors(z, self.model)
        for k in before:
            np.testing.assert_allclose(before[k], after[k])

    def test_checkpoints_only_use_validation_for_gate_and_step(self):
        val = learn.take(self.data, 1)
        f = learn.inputs(val)
        for kind in ('uniform', 'weights'):
            w = correct.load(self.root/f'{kind}.npz')
            trace = read(self.root/f'{kind}.json')
            chosen = min(trace['history'], key=lambda x:x['score'])
            self.assertEqual(chosen['step'], trace['step'])
            score, gate = learn.score_gate(dict(w, gate=np.ones(3)), val, f)
            self.assertAlmostEqual(score, chosen['score'], places=7)
            np.testing.assert_array_equal(gate, w['gate'])

    def test_historical_layout_resampling_and_rgbd_reconstruction(self):
        result = learn_transfer.audit(self.root.parent, historical=True)
        self.assertEqual(result['layouts'], 12)
        src = learn.SOURCE/'paired'/'low'
        meta = read(src/'manifest.json')
        scan = learn_transfer._scan(src/'scan.npz', meta['scan_sha256'])
        reset, goal, _ = learn.protocol('paired')[2]('low')[0]
        rows = learn_transfer.episode(src, 0, 'low', scan, reset, goal)
        ids = np.flatnonzero(self.data['episode'] == 0)
        self.assertEqual(len(ids), len(rows))
        for i,row in zip(ids, rows):
            for key in ('command','prediction','target','start','origin'):
                np.testing.assert_allclose(row[key], self.data[key][i], rtol=0., atol=1.e-6)


if __name__ == '__main__':
    unittest.main()
