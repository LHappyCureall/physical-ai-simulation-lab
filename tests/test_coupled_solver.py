"""CPU double and FP32 checks for the masked block Newton solver."""
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from coupled_lab.solver import inverse_blocks, pcg, residual, solve
    from implicit_lab.solver import solve as legacy


def _sample():
    """Two worlds with stick, separation and sliding, strictly off the cone rims."""
    gen = torch.Generator().manual_seed(270)
    B = .08*torch.randn(2, 9, 12, generator=gen, dtype=torch.double)
    u = B.new_tensor([[.04, -.02, -1.], [.08, .2, 1.3], [1., -.4, -.1]]).repeat(2, 1, 1)
    n = torch.zeros_like(u)
    n[..., 2] = 1.
    mu = torch.full_like(n[..., :1], .45)
    w = B.new_tensor([.7, 1.2, .5]).reshape(1, 3, 1).repeat(2, 1, 1)
    return B, u, n, mu, w


def _relative(x, args):
    norm = lambda v: v.norm(dim=(1, 2))
    initial = norm(residual(torch.zeros_like(x), *args)[0])
    return norm(residual(x, *args)[0])/initial.clamp_min(1.e-6)


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class CoupledSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_spd_inverse_keeps_translation_rotation_couplings(self):
        gen = torch.Generator().manual_seed(271)
        A = torch.randn(4, 24, 24, generator=gen, dtype=torch.double)
        H = torch.eye(24)+A.transpose(1, 2)@A
        blocks = torch.stack([H[:, i:i+6, i:i+6] for i in range(0, 24, 6)], 1)
        inv = inverse_blocks(H)
        torch.testing.assert_close(inv, torch.linalg.inv(blocks), rtol=1.e-12, atol=1.e-13)
        torch.testing.assert_close(inv, inv.transpose(-1, -2))
        self.assertGreater(torch.linalg.eigvalsh(inv).min(), 0.)
        self.assertGreater(inv[..., :3, 3:].abs().max(), .01)
        torch.testing.assert_close(inverse_blocks(H.float()).double(), inv,
                                   rtol=1.e-5, atol=1.e-7)
        # With no off-body terms, one block-PCG step solves the entire system.
        uncoupled = torch.stack([torch.block_diag(*row) for row in blocks])
        rhs = torch.randn(4, 24, 1, generator=gen, dtype=H.dtype)
        delta, _ = pcg(uncoupled, rhs, 1)
        torch.testing.assert_close(delta, torch.linalg.solve(uncoupled, rhs),
                                   rtol=1.e-12, atol=1.e-13)

    def test_inner_forcing_is_local_to_each_world(self):
        gen = torch.Generator().manual_seed(272)
        A = torch.randn(1, 20, 12, generator=gen, dtype=torch.double)
        H = (torch.eye(12)+A.transpose(1, 2)@A).expand(3, -1, -1)
        rhs = torch.randn(1, 12, 1, generator=gen, dtype=H.dtype).expand(3, -1, -1)
        active = torch.tensor([False, True, True]).reshape(3, 1, 1)
        eta = rhs.new_tensor([.05, .5, 1.e-10]).reshape(3, 1, 1)
        delta, steps = pcg(H, rhs, 16, active, eta)
        self.assertEqual(steps[0].item(), 0)
        self.assertEqual(delta[0].norm().item(), 0.)
        self.assertGreater(steps[1], 0)
        self.assertLess(steps[1], steps[2])
        for k in (1, 2):
            self.assertLessEqual((H[k]@delta[k]-rhs[k]).norm(), eta[k]*rhs[k].norm())
        torch.testing.assert_close(delta[2], torch.linalg.solve(H[2], rhs[2]))

    def test_mask_freezes_converged_and_inactive_worlds(self):
        # First world has no load. The other has one analytic sticking contact
        # j = w/(1 + w ||b||²), with off-centre lever b and unit approach speed.
        B = torch.zeros(2, 3, 6, dtype=torch.double)
        B[:, 2, 2], B[:, 2, 4] = .8, .4
        n = B.new_tensor([0., 0., 1.]).reshape(1, 1, 3).repeat(2, 1, 1)
        mu = B.new_full((2, 1, 1), .3)
        w = B.new_tensor([0., .6]).reshape(2, 1, 1)
        x, info = solve(B, -n, n, mu, w, diagnostics=True)
        b = B[:, 2, :, None]
        torch.testing.assert_close(x, b*w/(1+w*b.square().sum(1, keepdim=True)))
        for key in ('outer', 'inner'):
            torch.testing.assert_close(info[key], torch.tensor([0, 1]))

    def test_legacy_scalar_and_budget_contract(self):
        args = _sample()
        for mode, steps, total in [('scalar', 3, 15), ('block', 3, 15), ('tight', 7, 70)]:
            x, info = solve(*args, mode=mode, diagnostics=True)
            if mode == 'scalar':
                torch.testing.assert_close(x, legacy(*args), rtol=0., atol=0.)
            self.assertEqual(set(info), {'outer', 'inner'})
            torch.testing.assert_close(info['outer'], torch.full((2,), steps))
            torch.testing.assert_close(info['inner'], torch.full((2,), total))
        with self.assertRaises(ValueError):
            solve(*args, mode='unknown')
        with self.assertRaises(ValueError):
            solve(args[0][..., :11], *args[1:])

    def test_fp32_coupled_systems_and_independent_lanes(self):
        gen = torch.Generator().manual_seed(273)
        B = torch.randn(20, 36, 24, generator=gen)*.45
        u = torch.randn(20, 12, 3, generator=gen)
        n = torch.nn.functional.normalize(torch.randn(20, 12, 3, generator=gen), dim=-1)
        mu = .15+.4*torch.rand(20, 12, 1, generator=gen)
        w = torch.rand(20, 12, 1, generator=gen)
        w[0] = 0.
        args = [v.requires_grad_() for v in (B, u, n, mu, w)]
        x, info = solve(*args, diagnostics=True)
        self.assertLessEqual(info['outer'].max(), 5)
        self.assertTrue((info['inner'] <= 6*info['outer']).all())
        self.assertTrue((info['inner'] >= info['outer']).all())
        error = _relative(x, args)
        # The target is a stopping threshold. The iteration cap may bind first.
        self.assertTrue(((error <= .001001) | (info['outer'] == 5)).all())
        self.assertLess(error.median(), .001)
        for grad in torch.autograd.grad(x.sum(), args):
            self.assertTrue(torch.isfinite(grad).all())
        perm = torch.randperm(20, generator=gen)
        reordered, work = solve(*(a[perm] for a in args), diagnostics=True)
        torch.testing.assert_close(x[perm], reordered, atol=2.e-6, rtol=1.e-5)
        for k in work:
            torch.testing.assert_close(info[k][perm], work[k])

    def test_implicit_adjoint_away_from_switches(self):
        # Compare the converged implicit solution to a central difference.
        # The adaptive stopping rule itself is intentionally not differentiated.
        args = tuple(q.requires_grad_() for q in _sample())
        x = solve(*args, mode='tight')
        self.assertLess(_relative(x, args).max(), 1.e-7)
        gen = torch.Generator().manual_seed(274)
        upstream = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        grads = torch.autograd.grad((x*upstream).sum(), args)
        with torch.no_grad():
            B, u, n, mu, w = args
            y = -u-(B@x).reshape_as(u)
            a = (n*y).sum(-1, keepdim=True)
            r = (y-n*a).norm(dim=-1, keepdim=True)
            self.assertGreater((r-mu*a).abs().min(), .2)
            self.assertGreater((a+mu*r).abs().min(), .2)
            eps = 1.e-4
            for k, (t, grad) in enumerate(zip(args, grads)):
                d = torch.randn(t.shape, generator=gen, dtype=x.dtype)
                if t is n:
                    d = d-(d*n).sum(-1, keepdim=True)*n
                d = d/d.norm()
                values = []
                for scale in (-eps, eps):
                    sample = list(args)
                    sample[k] = t+scale*d
                    if t is n:
                        sample[k] = torch.nn.functional.normalize(sample[k], dim=-1)
                    root = solve(*sample, mode='tight')
                    # Polish potential ties to avoid amplifying roundoff by 1/eps.
                    F, H, _ = residual(root, *sample, torch.eye(12, dtype=x.dtype),
                                       torch.eye(3, dtype=x.dtype))
                    root = root-torch.linalg.solve(H, F)
                    self.assertLess(_relative(root, sample).max(), 1.e-12)
                    values.append((root*upstream).sum())
                numerical = (values[1]-values[0])/(2*eps)
                torch.testing.assert_close((grad*d).sum(), numerical, rtol=1.e-6, atol=2.e-8)


if __name__ == '__main__':
    unittest.main()
