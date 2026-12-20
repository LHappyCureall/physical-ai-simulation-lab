"""V45 action scorer invariance, paired training boundaries and reproducibility."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from passage_lab import policy, policy_fit
from pose_lab.audit import read
from spatial_lab.robot import arm_layout


class ActionScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = policy.DEFAULT.parent
        cls.model = policy.load()
        with np.load(folder/'samples.npz', allow_pickle=False) as source:
            cls.archive = dict(source)
        cls.saved = read(folder/'scores.json')

    def setUp(self):
        self.state = self.archive['state'][0].copy()
        self.origin = self.state.copy()
        self.goal = np.array([.575, .009])
        self.commands = self.archive['command'][:8].copy()
        self.poses = self.archive['state'][1:9].copy()
        self.layout = arm_layout('low')

    def prediction(self, budget=4):
        return policy.cost(self.model, self.state, self.origin, self.goal, self.commands,
                           self.poses, self.layout, budget)

    def test_batched_and_scalar_match(self):
        values = self.prediction()
        self.assertEqual(values.shape, (8,))
        ref = [policy.cost(self.model, self.state, self.origin, self.goal, u[None],
                           p[None], self.layout, 4)[0] for u,p in zip(self.commands,self.poses)]
        np.testing.assert_allclose(values, ref, atol=1.e-12)
        self.assertLessEqual(np.max(np.abs(values)), .012)
        self.assertLessEqual(np.max(np.abs(self.prediction(1))), .003)

    def test_translation_and_quaternion_sign_invariance(self):
        before = self.prediction()
        shift = np.array([-.11, .09])
        for s in (self.origin, self.state, self.poses):
            s[..., :2] += shift
            s[..., 3:] *= -1.
        self.goal += shift
        self.commands[:, :4] += np.tile(shift,2)
        np.testing.assert_allclose(before, self.prediction(), atol=1.e-12)

    def test_support_of_axis_aligned_tile(self):
        u = np.array([[1.,0.],[0.,1.]])
        cells = np.array([[.02,0.],[-.02,0.]])
        width = policy._support(cells, np.zeros(2), u)
        np.testing.assert_allclose(width,[.033,.013])

    def test_invalid_batches(self):
        with self.assertRaises(ValueError):
            self.prediction(0)
        self.poses[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            self.prediction()
        self.poses = self.poses[1:]
        with self.assertRaises(ValueError):
            self.prediction()

    def test_missing_or_invalid_checkpoint(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'invalid.npz'
            np.savez(path, **dict(self.model, std=np.zeros(policy.WIDTH)))
            with self.assertRaises(ValueError):
                policy.load(path)
            np.savez(path, wrong=0.)
            with self.assertRaises(ValueError):
                policy.load(path)

    def test_pairs_must_share_a_layout_stroke_and_start(self):
        command = self.commands[:1].repeat(6,0)
        command[:, 0] += np.arange(6)*.01
        states = self.state[None].repeat(6, 0)
        states[2, 0, 0] += .005
        states[3, 1, 3:] = [0.,0.,.9,.43588989]
        states[0, 1, 3:] = states[1, 1, 3:] = [0.,0.,0.,1.]
        d = dict(command=command, state=states, group=np.array([0,0,0,0,1,0]),
                 stroke=np.array([1,1,1,1,1,2]))
        np.testing.assert_array_equal(policy_fit.pairs(d), [[1,0]])

    def test_all_layouts_stay_in_one_split(self):
        x = self.archive
        self.assertTrue(np.all(x['y'].sum(1) <= 1))
        for g in np.unique(x['group']):
            self.assertEqual(len(set(x['part'][x['group'] == g])),1)
        bad = dict(x, part=x['part'].copy())
        bad['part'][0] = (bad['part'][0]+1)%3
        with self.assertRaises(ValueError):
            policy_fit.train(bad)

    def test_test_labels_cannot_influence_fit_or_calibration(self):
        x = dict(self.archive, y=self.archive['y'].copy())
        x['y'][x['part'] == 2] = x['y'][x['part'] == 2, ::-1]
        model, info = policy_fit.train(x)
        for k, v in model.items():
            np.testing.assert_allclose(self.model[k], v, atol=1.e-6, rtol=1.e-5)
        self.assertEqual(info['deployed'], self.saved['deployed'])
