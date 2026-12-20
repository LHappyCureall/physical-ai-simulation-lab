"""V54 historical Franka training and planner interface."""
import unittest
import numpy as np

from continual_lab.response import features
from terminal_lab import onset, onset_train as train


class OnsetTests(unittest.TestCase):
    def test_real_feature_contract(self):
        start = np.zeros((3, 7))
        start[:, 6] = 1.
        start[:, 0] = [0., .08, .14]
        cmd = np.array([[-.03, 0., .06, 0., .43], [-.03, .004, .031, .007, .42]])
        end = np.tile(start, (2, 1, 1))
        end[:, 0, 0] = [.05, .02]
        x, _ = features(start, cmd, end, .31, .21, .071)
        models = onset.load()
        self.assertEqual(set(models), {'balanced', 'uniform'})
        for net in models.values():
            p = onset.predict(net, x)
            self.assertEqual(p.shape, (2, 3))
            self.assertEqual(onset.predict(net, x[:0]).shape, (0, 3))
            self.assertTrue((p >= 0.).all())
            np.testing.assert_allclose(p.sum(1), 1.)
            np.testing.assert_allclose(p[:1], onset.predict(net, x[:1]))
            self.assertGreater(np.linalg.norm(p[1]-p[0]), 1.e-5)
            self.assertFalse(net['w'].flags.writeable)
            for bad in (x[:, :-1], x[0], x*np.nan):
                with self.assertRaises(ValueError):
                    onset.predict(net, bad)

    def test_weights_and_conditional_gradients(self):
        y = np.array([0, 0, 1, 2, 2, 2])
        w = train.weights(y, 'balanced')
        np.testing.assert_allclose(np.bincount(y, w), np.ones(3)/3)
        np.testing.assert_allclose(train.weights(y, 'uniform'), np.ones(6)/6)
        net = {k: v.copy() for k, v in onset.load()['balanced'].items()}
        x = np.random.default_rng(1).normal(size=(6, onset.WIDTH))
        def loss():
            p = onset.forward(net, x)[1][0]
            return -np.dot(w, np.log(np.stack((1.-p[:, 0], p[:, 0]*(1.-p[:, 1]),
                                              p[:, 0]*p[:, 1]), 1)[np.arange(len(y)), y]))
        g = train.gradient(net, x, y, w)['c']
        for col in (0, 1):
            net['c'][0, 0, col] += 1.e-6
            high = loss()
            net['c'][0, 0, col] -= 2.e-6
            low = loss()
            net['c'][0, 0, col] += 1.e-6
            self.assertAlmostEqual(g[0, 0, col], (high-low)/2.e-6, places=7)

    def test_continuity_and_channel_separation(self):
        bit = np.zeros((80, 2), bool)
        bit[23:26, 0] = True
        bit[[29, 54], 0] = True
        self.assertEqual(train.fresh_edges(bit, 24, 54, 1), 1)
        self.assertEqual(train.fresh_edges(bit, 24, 54, 24), 0)
        self.assertEqual(train.fresh_edges(bit, 24, 55, 24), 1)
        bit[25, 1] = True
        self.assertEqual(train.fresh_edges(bit, 24, 55, 24), 2)

    def test_historical_isolation(self):
        self.assertFalse(set(train.TRAIN) & set(train.HOLDOUT))
        folder = onset.DEFAULT.parent
        report = train.read(folder/'training.json')
        self.assertEqual(report['source'], train.SOURCE)
        self.assertEqual(report['sha256'], train.digest(onset.DEFAULT))
        self.assertEqual(report['splits']['fit']['classes'], [73, 85, 401])
        self.assertEqual(report['splits']['holdout']['classes'], [25, 12, 97])
        self.assertEqual(report['selected'], max(report['cross_validation'],
                                                key=lambda row: row['objective'])['step'])
        self.assertEqual(train.read(folder/'assessment.json')['weights'], report['sha256'])


if __name__ == '__main__':
    unittest.main()
