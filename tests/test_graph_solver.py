"""V14 shared-contact invariants on synthetic states, with no saved weights."""
import unittest

import numpy as np

from graph_lab.solver import build, infer, joint_solve, solver
from impact_lab.protocol import DRAG, HZ, LIMIT
from impact_lab.rollout import rollout

try:
    import torch
except ImportError:
    torch = None


def fork():
    # Three edges sharing sphere 0. The second arena also has two wall contacts.
    p = np.array([[[0., 0.], [.08, .06], [.08, -.06], [-.1, 0.]]])
    v = np.array([[[.8, -.1], [.01, -.1], [-.02, 0.], [1.02, .02]]])
    a = np.array([[[.19, .05, 0], [.35, .05, 1], [.24, .05, 2], [.18, .05, 0]]])
    return np.concatenate((p, p+[.32, 0.])), v.repeat(2, 0), a.repeat(2, 0)


def network():
    rng = np.random.default_rng(1417)
    params = {}
    for name, inputs, outputs in [('embed', 14, 8), ('first', 24, 8), ('second', 24, 8), ('out', 8, 2)]:
        params[name+'.weight'] = rng.normal(0, .18, (outputs, inputs)).astype('f')
        params[name+'.bias'] = rng.normal(0, .1, outputs).astype('f')
    return params


class SolverTests(unittest.TestCase):
    def test_velocity_and_motion_complementarity(self):
        # Construct a known complementary solution for both signs of coupling.
        matrix = np.array([[[1., -.35], [-.55, 1.]], [[1., .24], [.62, 1.]]])
        expected = np.array([[[.7, .5], [.25, 0.]], [[0., 0.], [.5, .8]]])
        rhs = matrix@expected - .2*(expected == 0)
        value = joint_solve(matrix, rhs)
        slack = matrix@value-rhs
        np.testing.assert_allclose(value, expected, atol=1.e-8)
        self.assertGreaterEqual(value.min(), 0)
        self.assertGreaterEqual(slack.min(), -1.e-8)
        np.testing.assert_allclose(value*slack, 0., atol=1.e-8)

    def test_pair_impulses_balance_after_drive_and_damping(self):
        p, v, a = (x[:1] for x in fork())  # no external reaction from walls
        m = a[..., :1]
        f = np.random.default_rng(21).normal(0., .3, p.shape)
        free = (v+f/m/HZ)*(1-DRAG/HZ)
        initial = np.concatenate((p, v), -1)
        independent = rollout(initial, a, f[:, None], 'nominal')[:, 1]
        for net in (None, network()):
            coupled = solver(net)
            velocity, drift = coupled(p, free, a, 'nominal', HZ, LIMIT)
            for field in (velocity, drift):
                np.testing.assert_allclose((m*field).sum(1), (m*free).sum(1), atol=1.e-12)
            path = rollout(initial, a, f[:, None], 'nominal', coupled=coupled)
            np.testing.assert_allclose(path[:, 1, :, 2:], velocity, atol=1.e-7)
            np.testing.assert_allclose(path[:, 1, :, :2], p+drift/HZ, atol=1.e-7)
            self.assertGreater(abs(path[:, 1]-independent).max(), .1)

    def test_sphere_permutation_and_rotation(self):
        p, v, a = fork()
        order = [2, 3, 1, 0]
        rot = np.array([[0., 1.], [-1., 0.]])
        initial = np.concatenate((p, v), -1)
        f = np.random.default_rng(28).normal(0., .4, (2, 20, 4, 2))

        def turn(state):
            return (state.reshape(*state.shape[:-1], 2, 2)@rot).reshape(state.shape)

        for net in (None, network()):
            fn = solver(net)
            expected = fn(p, v, a, 'nominal', HZ, LIMIT)
            perm = fn(p[:, order], v[:, order], a[:, order], 'nominal', HZ, LIMIT)
            rotated = fn(p@rot, v@rot, a, 'nominal', HZ, LIMIT)
            for value, other, turned in zip(expected, perm, rotated):
                np.testing.assert_allclose(value[:, order], other, atol=1.e-7)
                np.testing.assert_allclose(value@rot, turned, atol=1.e-7)
            path = rollout(initial, a, f, 'nominal', coupled=fn)
            reordered = rollout(initial[:, order], a[:, order], f[:, :, order], 'nominal', coupled=fn)
            turned = rollout(turn(initial), a, f@rot, 'nominal', coupled=fn)
            np.testing.assert_allclose(path[:, :, order], reordered, atol=1.e-6)
            np.testing.assert_allclose(turn(path), turned, atol=1.e-6)

    def test_isolated_edges_match_v13_even_in_shared_world(self):
        p, v, a = fork()
        pair = np.array([[[-.1, .3, .7, 0.], [0., .3, -.6, -.1]]])
        a2 = a[:1, :2]
        f = np.zeros((1, 1, 2, 2))
        expected = rollout(pair, a2, f, 'nominal')
        combined = np.concatenate((np.concatenate((p[:1], v[:1]), -1), pair), axis=1)
        both = np.concatenate((a[:1], a2), 1)
        for net in (None, network()):
            fn = solver(net)
            np.testing.assert_array_equal(rollout(pair, a2, f, 'nominal', coupled=fn), expected)
            result = rollout(combined, both, np.zeros((1, 1, 6, 2)), 'nominal', coupled=fn)
            np.testing.assert_allclose(result[:, :, -2:], expected, atol=1.e-7)

    @unittest.skipIf(torch is None, 'Optional training dependency PyTorch')
    def test_graph_numpy_torch_parity_and_padding(self):
        from graph_lab.train import Graph

        p, v, a = fork()
        x, links, impulse, _ = build(p, v, a, 'nominal', HZ, LIMIT, width=8)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = Graph(8).eval()
            params = network()
            model.load_state_dict({k: torch.from_numpy(value) for k, value in params.items()})
            expected = model(*(torch.tensor(t, dtype=torch.float32) for t in (x, links, impulse)))
        actual = infer(x, links, impulse, params)
        np.testing.assert_allclose(actual, expected.numpy(), atol=2.e-7)
        np.testing.assert_array_equal(actual[:, 5:], 0.)
        self.assertGreater(np.max(abs(actual-impulse)), 1.e-5)
        self.assertGreaterEqual(actual.min(), 0.)
