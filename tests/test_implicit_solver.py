"""Numerical checks for the mass-scaled cone solve and its implicit adjoint."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from implicit_lab.solver import cone, pcg, residual, solve


def smooth_contacts():
    """Two small systems with stick, separation and two distinct sliding contacts."""
    rng = np.random.default_rng(2550)
    B = torch.from_numpy(.14*rng.standard_normal((2, 12, 5)))
    y = torch.tensor([[.1, .05, 1.4], [.1, -.3, -1.3], [1., -.4, .2],
                      [-.8, .8, -.05]], dtype=torch.double).repeat(2, 1, 1)
    n = torch.zeros_like(y)
    n[..., 2] = 1.
    # Rotate one world so the cone derivative must work for off-axis normals.
    R = torch.tensor([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]], dtype=y.dtype)
    y[1], n[1] = y[1]@R, n[1]@R
    mu = torch.from_numpy(rng.uniform(.35, .6, (2, 4, 1)))
    w = torch.from_numpy(rng.uniform(.4, 1.2, (2, 4, 1)))
    return B, -y, n, mu, w


def scenes(batch=48):
    """Same initial states for each budget. Four tumbling bodies converge on a table."""
    from scipy.spatial.transform import Rotation
    from implicit_lab.engine import Engine
    from recursive_lab.model import inputs
    from unified_lab.shapes import catalog, offsets

    rng = np.random.default_rng(2525)
    layout = tuple(offsets(catalog()[i]) for i in (11, 3, 39, 32))
    s = np.zeros((batch, 4, 13))
    signs = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    s[..., :2] = signs*rng.uniform(.034, .046, (batch, 4, 2))
    s[..., 2] = rng.uniform(.117, .126, (batch, 4))
    rot = rng.normal(size=(batch*4, 3))*[.06, .06, 1.3]
    s[..., 3:7] = Rotation.from_rotvec(rot).as_quat().reshape(batch, 4, 4)
    s[..., 7:9] = -signs*rng.uniform(.18, 1., (batch, 4, 2))
    s[..., 9] = -rng.uniform(.25, .9, (batch, 4))
    s[..., 10:] = rng.normal(size=(batch, 4, 3))*4
    state, shape = inputs(s, layout, rng.uniform(-.9, .9, (batch, 4, 8)))
    engine = Engine(4, 'cpu', torch.double)
    action = torch.zeros_like(state[0])
    return {mode: engine.step(state, action, shape, None, mode=mode, diagnostics=True)[1]
            for mode in ('fixed', 'unscaled', 'tight')}


@unittest.skipIf(torch is None, 'Requires CPU PyTorch')
class ImplicitSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_cone_projection_and_jacobian(self):
        _, u, n, mu, _ = smooth_contacts()
        y = -u
        eye = torch.eye(3, dtype=y.dtype)
        projected, derivative = cone(y, n, mu, eye)
        normal = (projected*n).sum(-1, keepdim=True)
        tangent = (projected-normal*n).norm(dim=-1, keepdim=True)
        self.assertTrue((tangent <= mu*normal+1.e-14).all())
        # Moreau decomposition: the remainder is orthogonal, in the polar cone.
        rem = y-projected
        a = (rem*n).sum(-1, keepdim=True)
        self.assertTrue((a+mu*(rem-a*n).norm(dim=-1, keepdim=True) <= 1.e-14).all())
        self.assertLess(((rem*projected).sum(-1)).abs().max(), 1.e-14)
        torch.testing.assert_close(derivative[:, 0], eye.expand(2, 3, 3))
        torch.testing.assert_close(derivative[:, 1], torch.zeros_like(derivative[:, 1]))
        torch.testing.assert_close(derivative, derivative.transpose(-1, -2))
        eig = torch.linalg.eigvalsh(derivative)
        self.assertGreaterEqual(eig.min(), -1.e-14)
        self.assertLessEqual(eig.max(), 1.+1.e-14)
        eps = 1.e-6
        numeric = torch.stack([(cone(y+eps*d, n, mu)-cone(y-eps*d, n, mu))/(2*eps)
                               for d in eye], -1)
        torch.testing.assert_close(derivative, numeric, rtol=1.e-8, atol=2.e-10)

    def test_preconditioned_cg_and_inactive_world(self):
        rhs = torch.tensor([[1., -3., 2., .5], [0., 0., 0., 0.]],
                           dtype=torch.double).unsqueeze(-1)
        D = torch.diag(rhs.new_tensor([1., 10., 100., 1000.])).repeat(2, 1, 1)
        expected = torch.linalg.solve(D, rhs)
        torch.testing.assert_close(pcg(D, rhs, 1), expected, atol=1.e-14, rtol=1.e-14)
        self.assertGreater((pcg(D, rhs, 1, scaled=False)-expected).norm(), .5)
        # Dense SPD contact system, including a different right-hand side per world.
        args = smooth_contacts()
        x = rhs.new_zeros((2, 5, 1))
        F, H, _ = residual(x, *args, torch.eye(5, dtype=x.dtype), torch.eye(3, dtype=x.dtype))
        exact = torch.linalg.solve(H, F)
        for scaled in (False, True):
            torch.testing.assert_close(pcg(H, F, 5, scaled), exact, atol=1.e-12, rtol=1.e-12)

    def test_stationarity_and_hessian(self):
        B, u, n, mu, w = args = smooth_contacts()
        x = B.new_tensor([.2, -.05, .1, .15, -.1]).repeat(2, 1).unsqueeze(-1)
        eye = torch.eye(5, dtype=x.dtype)
        F, H, _ = residual(x, *args, eye, torch.eye(3, dtype=x.dtype))
        torch.testing.assert_close(H, H.transpose(-1, -2))
        self.assertGreaterEqual(torch.linalg.eigvalsh(H).min(), 1.-1.e-13)

        def energy(q):
            c = cone(-u-(B@q).reshape_as(u), n, mu)
            return .5*(q.square().sum((1, 2))+(w*c.square()).sum((1, 2)))

        eps = 1.e-5
        for k, d in enumerate(eye.unsqueeze(-1)):
            low, high = x-eps*d, x+eps*d
            grad = (energy(high)-energy(low))/(2*eps)
            col = (residual(high, *args)[0]-residual(low, *args)[0])/(2*eps)
            torch.testing.assert_close(F[:, k, 0], grad, atol=1.e-9, rtol=1.e-8)
            torch.testing.assert_close(H[..., k], col[..., 0], atol=1.e-9, rtol=1.e-8)
        # The accepted line search cannot raise the original energy.
        current = energy(torch.zeros_like(x))
        for steps in range(1, 5):
            after = energy(solve(*args, newton=steps, krylov=1))
            self.assertTrue((after <= current+1.e-12).all())
            current = after

    def test_implicit_vjp_for_all_parameters(self):
        # The IFT differentiates the root. Require convergence before comparing
        # against finite differences; a truncated Newton path can differ.
        args = tuple(t.requires_grad_() for t in smooth_contacts())
        B, u, n, mu, w = args
        x = solve(*args)
        rng = np.random.default_rng(2560)
        upstream = torch.from_numpy(rng.standard_normal(x.shape))
        values = torch.autograd.grad((x*upstream).sum(), args)
        with torch.no_grad():
            self.assertLess(residual(x, *args)[0].norm(), 1.e-8)
            y = -u-(B@x).reshape_as(u)
            a = (y*n).sum(-1, keepdim=True)
            radius = (y-a*n).norm(dim=-1, keepdim=True)
            self.assertGreater((radius-mu*a).abs().min(), .2)
            self.assertGreater((a+mu*radius).abs().min(), .2)
            eps = 2.e-5
            for i, (t, grad) in enumerate(zip(args, values)):
                with self.subTest(parameter=('B', 'u', 'n', 'mu', 'w')[i]):
                    d = torch.from_numpy(rng.standard_normal(t.shape))
                    if t is n:
                        d = d-(d*n).sum(-1, keepdim=True)*n
                    d = d/d.norm()
                    losses = []
                    for sign in (-1, 1):
                        q = list(args)
                        q[i] = t+sign*eps*d
                        if t is n:
                            q[i] = q[i]/q[i].norm(dim=-1, keepdim=True)
                        root = solve(*q, newton=7, krylov=10)
                        # Energy rounding can reject a tiny final Newton step.
                        # Polish the FD oracle with a dense linear solve to avoid
                        # dividing its stopping error by the perturbation size.
                        F, H, _ = residual(root, *q, torch.eye(5, dtype=x.dtype),
                                           torch.eye(3, dtype=x.dtype))
                        self.assertLess(F.norm(), 1.e-7)
                        root = root-torch.linalg.solve(H, F)
                        self.assertLess(residual(root, *q)[0].norm(), 1.e-13)
                        losses.append((root*upstream).sum())
                    numerical = (losses[1]-losses[0])/(2*eps)
                    self.assertGreater(numerical.abs(), 1.e-5)
                    torch.testing.assert_close((grad*d).sum(), numerical,
                                               rtol=2.e-6, atol=2.e-8)

    def test_zero_contact_float32(self):
        args = [t.float() for t in smooth_contacts()]
        args[-1].zero_()
        x = solve(*(q.requires_grad_() for q in args))
        gradients = torch.autograd.grad(x.sum(), args)
        torch.testing.assert_close(x, torch.zeros_like(x))
        for g in gradients:
            self.assertTrue(torch.isfinite(g).all())
        # d x / d w need not vanish, even at w=0.
        for grad in gradients[:-1]:
            torch.testing.assert_close(grad, torch.zeros_like(grad))

    def test_matched_four_body_scenes(self):
        data = scenes()
        initial = data['fixed']['initial']
        self.assertGreater(initial.min(), 1.e-3)
        errors = {}
        for mode, d in data.items():
            torch.testing.assert_close(d['initial'], initial)
            self.assertGreater(d['multi_pairs'].sum(), 0)
            errors[mode] = d['residual']/initial
            self.assertTrue(torch.isfinite(errors[mode]).all())
        # Aggregate comparisons only. Jacobi scaling need not help every system.
        self.assertLess(errors['fixed'].median(), .015)
        self.assertLess(errors['tight'].max(), .001)
        self.assertLess(errors['tight'].median(), errors['fixed'].median()*.01)
        self.assertLess(errors['fixed'].mean(), errors['unscaled'].mean())


if __name__ == '__main__':
    unittest.main()
