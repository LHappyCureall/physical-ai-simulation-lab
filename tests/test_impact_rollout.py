"""V13 sampler and dynamics invariants with synthetic inputs only."""
import unittest
from unittest.mock import patch

import numpy as np

from impact_lab import protocol
from impact_lab.contacts import features
from impact_lab.protocol import BLOCK, DRAG, HZ, LIMIT
from impact_lab.rollout import error, response, rollout

try:
    import torch
except ImportError:
    torch = None


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        # Preserve seed identities and body counts while avoiding benchmark draws.
        sizes = {k: (12, n, 3*BLOCK) for k, (_, n, _) in protocol.SPLITS.items()}
        seeds = {k: s+100000 for k, s in protocol.SEED.items()}
        for mapping, values in ((protocol.SPLITS, sizes), (protocol.SEED, seeds)):
            context = patch.dict(mapping, values)
            context.start()
            self.addCleanup(context.stop)

    def test_reproducible_disjoint_arenas(self):
        seen = set()
        for split in ('train', 'val', 'test', 'crowded'):
            w, n, ticks = protocol.SPLITS[split]
            s, a, f = protocol.sample(split)
            self.assertEqual((s.shape, a.shape, f.shape), ((w, n, 4), (w, n, 3), (w, ticks, n, 2)))
            for x, repeat in zip((s, a, f), protocol.sample(split)):
                self.assertEqual(x.dtype, np.float32)
                self.assertTrue(np.isfinite(x).all())
                np.testing.assert_array_equal(x, repeat)
            self.assertTrue((a[..., :2] > 0).all())
            self.assertTrue(np.isin(a[..., 2], np.arange(len(protocol.RESTITUTION))).all())
            p, r = s[..., :2], a[..., 1]
            self.assertTrue((np.abs(p)+r[..., None] < LIMIT).all())
            i, j = np.triu_indices(n, k=1)
            self.assertTrue((np.linalg.norm(p[:, i]-p[:, j], axis=-1) > r[:, i]+r[:, j]).all())
            for world in s:
                self.assertNotIn(world.tobytes(), seen)
                seen.add(world.tobytes())

    def test_matched_impulses_different_reversal_times(self):
        s, a, slow = protocol.sample('test')
        sr, ar, fast = protocol.sample('rapid')
        np.testing.assert_array_equal(sr, s)
        np.testing.assert_array_equal(ar, a)
        self.assertFalse(np.array_equal(slow, fast))
        w, _, n, _ = slow.shape
        slow, fast = [f.reshape(w, -1, BLOCK, n, 2).astype(float) for f in (slow, fast)]
        # Check every 400 ms block and body separately, including the return stroke.
        for transform in (lambda f: f, np.abs, lambda f: np.linalg.norm(f, axis=-1)):
            np.testing.assert_allclose(transform(slow).sum(2)/HZ, transform(fast).sum(2)/HZ, atol=1e-12)
        for f, period in ((slow, 24), (fast, 3)):
            dot = (f[:, :, 1:]*f[:, :, :-1]).sum(axis=(-2, -1))
            expected = np.arange(1, BLOCK) % period == 0
            np.testing.assert_array_equal(dot < 0, np.broadcast_to(expected, dot.shape))


def synthetic_model():
    """Nonconstant material and residual parameters independent of fitted weights."""
    rng = np.random.default_rng(19)
    model = {'table': rng.uniform(.55, .9, size=(4, 2)), 'release': np.array([.5, .1])}
    for k, width, inputs in [(0, 8, 8), (2, 8, 8), (4, 3, 8)]:
        model[f'net.{k}.weight'] = rng.normal(0., .15, (width, inputs))
        model[f'net.{k}.bias'] = rng.normal(0., .15, width)
    return model


class RolloutTests(unittest.TestCase):
    def test_contact_balances_momentum_after_force_and_drag(self):
        s = np.array([[[-.05, 0., .8, -.1], [.05, 0., -.4, .15]]])
        a = np.array([[[.18, .05, 0], [.31, .05, 2]]])
        f = np.array([[[[.9, -.5], [.1, .7]]]])
        m = a[..., :1]
        free = (s[..., 2:]+f[:, 0]/m/HZ)*(1-DRAG/HZ)
        for model in ('analytic', 'nominal', synthetic_model()):
            v = rollout(s, a, f, model)[:, 1, :, 2:]
            self.assertGreater(v[0, 1, 0], v[0, 0, 0])
            np.testing.assert_allclose((v*m).sum(1), (free*m).sum(1), atol=1e-7)
            np.testing.assert_allclose(v[..., 1], free[..., 1], atol=1e-7)

    def test_repeated_wall_rebounds(self):
        radius, speed = .05, 3.
        s = np.array([[[LIMIT-radius, 0., speed, 0.]]])
        a = np.array([[[.2, radius, 1]]])
        f = np.zeros((1, 10*HZ, 1, 2))
        for model in ('analytic', 'nominal', synthetic_model()):
            path = rollout(s, a, f, model)[0, :, 0]
            self.assertLess(path[1, 2], 0)
            self.assertGreater(np.count_nonzero(path[1:, 2]*path[:-1, 2] < 0), 2)
            self.assertLess(np.abs(path[:, 0]).max(), LIMIT)
            # Contacts form at tick boundaries. A crossing can overlap by one free step.
            self.assertLessEqual(np.abs(path[:, 0]).max()+radius, LIMIT+speed/HZ+1e-7)
            np.testing.assert_array_equal(path[:, [1, 3]], 0.)

    def test_permutation_and_quarter_turn_with_simultaneous_edges(self):
        s = np.array([[[-.1, 0, .6, 0], [0, 0, 0, 0], [.1, 0, -.5, 0], [.4, .2, .3, .1]]])
        a = np.array([[[.2, .05, 0], [.28, .05, 1], [.31, .05, 2], [.3, .05, 0]]])
        f = np.random.default_rng(27).normal(size=(1, 15, 4, 2))
        model = synthetic_model()
        expected = rollout(s, a, f, model)
        order = [2, 3, 1, 0]
        other = rollout(s[:, order], a[:, order], f[:, :, order], model)
        np.testing.assert_allclose(other, expected[:, :, order], atol=1e-6)
        rot = np.array([[0., 1.], [-1., 0.]])
        def turn(x):
            return (x.reshape(*x.shape[:-1], 2, 2) @ rot).reshape(x.shape)
        rotated = rollout(turn(s), a, f @ rot, model)
        np.testing.assert_allclose(rotated, turn(expected), atol=1e-6)

    def test_refresh_is_strictly_after_scoring(self):
        s = np.array([[[.1, -.1, .2, .1]]])
        a = np.array([[[.2, .05, 0]]])
        f = np.random.default_rng(31).normal(size=(1, 10, 1, 2))
        obs = np.array([[[-.2, .1, -.3, .25]]])
        t = 4
        original = rollout(s, a, f, 'nominal')
        refreshed = rollout(s, a, f, 'nominal', observations={t: obs})
        suffix = rollout(obs, a, f[:, t:], 'nominal')
        np.testing.assert_array_equal(refreshed[:, :t+1], original[:, :t+1])
        np.testing.assert_array_equal(refreshed[:, t+1:], suffix[:, 1:])
        truth = refreshed.copy()
        truth[:, t] = obs
        delta = error(truth, refreshed)
        self.assertEqual(delta.shape, (1, f.shape[1]))
        self.assertGreater(delta[0, t-1], 300.)  # mm, excludes initial state
        self.assertEqual(np.count_nonzero(delta), 1)

    @unittest.skipIf(torch is None, 'Optional training dependency PyTorch')
    def test_numpy_response_matches_torch_in_training_regime(self):
        from impact_lab.train import Contact

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(117)
            net = Contact().eval()
            net.table.uniform_(.55, .90)
            # Closing impacts above the bounce threshold and separating overlaps.
            i = np.array([0, 1, 2, 1, 0, 2])
            j = np.array([1, 3, 0, 2, 3, 1])
            c = np.array([.8, .18, 1.7, .05, -.07, -.8])
            g = np.array([.02, -.4, -.06, .01, -.15, -.02])
            x, scale = features(i, j, c, g)
            expected = net(torch.from_numpy(x)).numpy()*scale[:, None]
            model = {k: v.numpy() for k, v in net.state_dict().items()}
            predicted = np.column_stack(response(i, j, c, g, model))
            np.testing.assert_allclose(predicted, expected, rtol=1e-6, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
