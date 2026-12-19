"""Check that V32's parallel solve uses valid gradients and feasible final rollouts."""
import unittest

import numpy as np

from shooting_lab.robot import arm_layout, robot
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Requires PyTorch')
class ShootingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from shooting_lab.fit import REF
        from shooting_lab.surrogate import network
        cls.s, cls.g, _ = robot('dev')[0]
        cls.layout = arm_layout('dev')
        with np.load(REF/'shooting/push/weights.npz') as f:
            cls.net = network(f)

    def test_inverse_matches_dense(self):
        from shooting_lab.shoot import precondition
        rng = torch.Generator().manual_seed(31)
        g, m = .004*torch.randn(2, 2, 16, 4, generator=rng, dtype=torch.double)
        v = g.square()+m.square()
        D = torch.diag_embed((v+.000002**2).sqrt()+.00025)
        A = D+m[..., None]*m[..., None, :]/.004
        z = precondition(g, v, m)
        torch.testing.assert_close((A@z[..., None]).squeeze(-1), g)
        self.assertTrue(((z*g).sum(-1)>0.).all())

    def test_warm_shift_does_not_change_other_seeds(self):
        from shooting_lab.shoot import seeds
        old = np.array([.39, .01, .486, .03, .39])
        a = seeds(self.s, self.g, 1, None)
        b = seeds(self.s, self.g, 1, (old, .017))
        np.testing.assert_allclose(a[:, :-1], b[:, :-1])
        np.testing.assert_allclose(b[0, -1], [.01, -.007, .02, .39])

    def test_adjoint_with_finite_difference(self):
        from shooting_lab.surrogate import planar, pack_layout
        import copy
        model = copy.deepcopy(self.net).double()
        p = torch.tensor(planar(self.s)[None], dtype=torch.double, requires_grad=True)
        u = torch.tensor([[.36, .007, .463, -.012, .423]], dtype=torch.double, requires_grad=True)
        cells = torch.tensor(pack_layout(self.layout)[None], dtype=torch.double)
        z = torch.tensor([[.2, -.3]], dtype=torch.double)
        self.assertTrue(torch.autograd.gradcheck(lambda state, cmd:model(state, cmd, cells, z),
                                                  (p, u), eps=1.e-7, atol=1.e-5))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'Requires CUDA')
    def test_reintegrated_seeds_have_no_free_knot(self):
        from shooting_lab.shoot import ShootingGraph
        from shooting_lab.surrogate import planar, pack_layout
        import copy
        graph = ShootingGraph(2, copy.deepcopy(self.net).cuda())
        points = np.zeros((5, 3, 8))
        points[:, 0, 0] = np.linspace(-.6, .6, 5)
        for pre in (True, False):
            u, poses, gap = graph.search(self.s, self.s, self.g, self.layout, points, None, pre)
            self.assertEqual(u.shape, (32, 2, 5))
            self.assertTrue(np.isfinite(gap).all())
            state = torch.tensor(np.tile(planar(self.s), (160, 1, 1)), dtype=torch.float32)
            z = torch.tensor(np.tile(points[:, 0, :2], (32, 1)), dtype=torch.float32)
            cells = torch.tensor(pack_layout(self.layout), dtype=torch.float32).expand(160, -1, -1, -1)
            for t in (0, 1):
                c = torch.tensor(np.repeat(u[:, t], 5, axis=0), dtype=torch.float32)
                state = self.net(state, c, cells, z)
                expected = planar(poses[:, :, t].reshape(-1, 3, 7))
                delta = state.numpy()-expected
                delta[..., 2] = np.angle(np.exp(1j*delta[..., 2]))
                np.testing.assert_allclose(delta, 0., atol=2.e-5)

    def test_calibration_rank(self):
        from shooting_lab.fit import quantile
        self.assertEqual(quantile(np.arange(30)), 27)
        with self.assertRaises(ValueError):
            quantile(np.array([np.nan]*30))
