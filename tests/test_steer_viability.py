"""V43 layout isolation, geometry and terminal-state conventions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pose_lab.audit import read
from pose_lab.geometry import CELL
from spatial_lab.robot import arm_layout
from steer_lab import viability as net, viability_fit as fit


class TestViability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = net.DEFAULT.parent
        cls.model = net.load()
        with np.load(cls.path/'samples.npz', allow_pickle=False) as z:
            cls.data = dict(z)
        filename = read(cls.path/'records.json')['episodes'][0]['name']
        with np.load(fit.ROOT/filename, allow_pickle=False) as z:
            cls.goal = z['goal']
            cls.origin, cls.observed = z['observed'][:2]
        cls.layout = arm_layout('low')

    def test_layout_and_episode_isolation(self):
        records = read(self.path/'records.json')['episodes']
        groups = {}
        for i, episode in enumerate(records):
            group = episode['group']
            part = fit.PARTS.index(episode['partition'])
            self.assertEqual(groups.setdefault(group, part), part)
            ix = self.data['episode'] == i
            np.testing.assert_array_equal(self.data['part'][ix], part)
            np.testing.assert_array_equal(self.data['group'][ix], group)
            np.testing.assert_array_equal(self.data['y'][ix], int(episode['success']))
        self.assertEqual(len(records), 376)
        np.testing.assert_array_equal(np.bincount(list(groups.values())), [160, 32, 32])
        np.testing.assert_array_equal(np.bincount(self.data['part']), [912, 173, 220])
        self.assertTrue((self.data['x'][:, 0] > .010).all())
        self.assertTrue((self.data['x'][:, 1] <= .020).all())
        np.testing.assert_array_equal(self.data['stroke']+self.data['x'][:, 2], 5)

    def test_no_test_label_can_select_a_checkpoint(self):
        d = self.data
        altered = d['y'].copy()
        altered[d['part'] == 2] = 1.-altered[d['part'] == 2]
        model, result = fit.train(dict(d, y=altered))
        self.assertEqual(result['deployed'], 'geometry')
        for name, value in self.model.items():
            np.testing.assert_allclose(model[name], value, atol=1.e-7, rtol=1.e-5)

    def test_batch_is_independent_and_accepts_vector_budgets(self):
        batch = np.tile(self.observed[None], (4, 1, 1))
        batch[:, 0, 0] += np.linspace(0., .021, 4)
        original = batch.copy()
        steps = np.arange(1,5)
        p = net.predict(self.model, batch, self.origin, self.goal, self.layout, steps)
        isolated = [net.predict(self.model, pose[None], self.origin, self.goal,
                                self.layout, k)[0] for pose, k in zip(batch, steps)]
        np.testing.assert_allclose(p, isolated)
        np.testing.assert_array_equal(batch, original)
        self.assertTrue(((p >= 0.) & (p <= 1.)).all())

    def test_quaternion_sign_and_world_translation(self):
        batch = self.observed[None].copy()
        first = net.features(batch, self.origin, self.goal, self.layout, 2)
        batch[:, :, 3:] *= -1.
        origin = self.origin.copy()
        shift = np.array([.032, -.052])
        batch[:, :, :2] += shift
        origin[:, :2] += shift
        other = net.features(batch, origin, self.goal+shift, self.layout, 2)
        np.testing.assert_allclose(other, first, atol=1.e-10)

    def test_neighbor_limit_overrides_a_goal_hit(self):
        p = np.tile(self.origin[None], (4, 1, 1))
        p[:3, 0, :2] = self.goal
        p[1, 1, 0] += .0201
        p[2, 2, 1] -= .0201
        scores = net.predict(self.model, p, self.origin, self.goal, self.layout, [0, 1, 2, 0])
        np.testing.assert_array_equal(scores, [1., 0., 0., 0.])

    def test_axis_aligned_gap_at_the_shifted_goal(self):
        p = self.origin.copy()
        p[:, 3:] = [0., 0., 0., 1.]
        p[1, :2] = self.goal+[.035, 0.]
        p[2, :2] = self.goal+[0., .125]
        layout = [np.zeros((1, 2))]*3
        features = net.features(p[None], p, self.goal, layout, 1)
        for key in ('goal_gap', 'support_gap'):
            self.assertAlmostEqual(features[0, net.NAMES.index(key)], .035+.007-CELL)
        self.assertAlmostEqual(features[0, net.NAMES.index('support_after_move')], .035+.007-CELL+.020)

    def test_invalid_inputs_or_model_raise(self):
        for k in [-1, 1.2, 6, np.nan]:
            with self.assertRaises(ValueError):
                net.predict(self.model, self.observed[None], self.origin, self.goal, self.layout, k)
        with self.assertRaises(ValueError):
            net.features(self.observed, self.origin, self.goal, self.layout, 1)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'bad.npz'
            np.savez(path, **dict(self.model, std=np.zeros(net.WIDTH)))
            with self.assertRaises(ValueError):
                net.load(path)
