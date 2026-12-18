"""CPU verification of the coupled impulse law, generalized mass and gradients."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, FLOOR, HEIGHT
from spatial_lab.contact import RADIUS, solve
from spatial_lab.numerics import _controlled

try:
    import torch
except ImportError:
    torch = None


def setup(n=1):
    p = np.zeros((n, 3))
    p[:, 2] = FLOOR+HEIGHT/2.
    r = np.tile(np.eye(3), (n, 1, 1))
    v = np.zeros_like(p)
    v[:, 2] = -1.
    return p, r, v, np.zeros_like(v), np.zeros((n, 7, 2)), np.ones(n), np.full(n, .2), np.full(n, .4)


class SpatialContactTests(unittest.TestCase):
    def test_closed_form_pair(self):
        d = _controlled()
        self.assertAlmostEqual(d['speed_gap_m_s'], 0., places=9)
        self.assertAlmostEqual(d['obtained_Ns'], d['expected_Ns'], places=9)
        self.assertEqual(d['max_spin_rad_s'], 0.)

    def test_stick_slide_and_table_mix(self):
        a = setup()
        a[2][0, 0] = .2
        v, w, s = solve(*a, stats=True)
        self.assertAlmostEqual(v[0, 2], 0., places=7)
        self.assertAlmostEqual(v[0, 0]-w[0, 1]*HEIGHT/2., 0., places=7)
        self.assertEqual(s['sticking'], 1)
        a[2][0, 0] = 2.
        v, w, s = solve(*a, table_mu=.2, stats=True)
        self.assertEqual(s['sliding'], 1)
        self.assertAlmostEqual(v[0, 0], 2.-.3)
        self.assertAlmostEqual(s['normal_impulse'][0, 0], .2)
        self.assertAlmostEqual(s['tangent_impulse'][0, 0, 0], -.3*.2)
        self.assertLess(s['cone_violation'], 1.e-10)
        self.assertGreater(w[0, 1], 0.)
        self.assertLess(s['complementarity'], 1.e-9)
        v, w = solve(*a, friction=False)
        self.assertEqual(v[0, 0], 2.)
        np.testing.assert_allclose(w, 0.)
        v, w = solve(*a, torque=False)
        self.assertAlmostEqual(v[0, 0], 1.6)
        np.testing.assert_allclose(w, 0.)

    def test_no_attraction_and_speculative_gap(self):
        a = setup()
        a[0][0, 2] += .01
        v, w = solve(*a)
        self.assertAlmostEqual(v[0, 2], -.01/.025)
        a[2][0, 2] = .1
        v, w, s = solve(*a, stats=True)
        np.testing.assert_array_equal(v, a[2])
        np.testing.assert_array_equal(w, a[3])
        self.assertEqual(s['contacts'], 0)
        self.assertEqual(s['residual'], 0.)

    def test_parallel_axis_and_off_center_torque(self):
        p, r, v, w, tiles, count, mass, mu = setup()
        layout = np.array([[0., 0.], [CELL, 0.], [0., CELL]])
        layout -= layout.mean(0)
        count[0] = 3
        tiles[0, :3] = layout
        tiles[0, 3:] = layout[-1]
        r[0] = Rotation.from_euler('xyz', [.15, .23, .6]).as_matrix()
        vn, wn, data = solve(p, r, v, w, tiles, count, mass, mu, stats=True, friction=False)
        diag = np.array([CELL**2+HEIGHT**2, CELL**2+HEIGHT**2, 2*CELL**2])
        local = np.diag(diag)/12.
        for x, y in layout:
            pos = np.array([x, y, 0.])
            local += ((pos@pos)*np.eye(3)-np.outer(pos, pos))/3.
        expected = mass[0]*(r[0]@local@r[0].T)
        np.testing.assert_allclose(data['inertia'][0], expected, atol=1.e-14)
        self.assertGreater(np.linalg.norm(wn), .01)
        np.testing.assert_allclose(expected@wn[0], data['angular_impulse'][0], atol=1.e-14)
        np.testing.assert_allclose(mass[:, None]*(vn-v), data['linear_impulse'], atol=1.e-14)

    def test_pair_conserves_world_momentum(self):
        a = setup(2)
        p, r, v, w, _, _, mass, _ = a
        p[:, 0] = [-RADIUS, RADIUS]
        p[:, 2] = .4
        v[:, :2] = [[.4, .15], [-.17, .01]]
        w[1, 2] = 2.
        mass[1] = .31
        vn, wn, d = solve(*a, stats=True, table_mu=.01)
        dp = mass[:, None]*(vn-v)
        dl = np.einsum('...ij,...j->...i', d['inertia'], wn-w)
        np.testing.assert_allclose(dp.sum(0), 0., atol=1.e-12)
        np.testing.assert_allclose((dl+np.cross(p, dp)).sum(0), 0., atol=1.e-12)
        self.assertGreater(np.linalg.norm(dl), 1.e-6)
        np.testing.assert_allclose(solve(*a, pairs=False)[0], v)

    @unittest.skipIf(torch is None, 'Training dependency')
    def test_broadcast_cpu_parity_and_zero_gradients(self):
        p, r, v, w, xy, count, mass, mu = setup(2)
        p[:, 0] = [-.018, .018]
        v[:, 0] = [.34, -.24]
        p = np.broadcast_to(p, (2, 3, 2, 2, 3)).copy()
        p[1, ..., 2] += .4
        p[1, ..., 1, 0] += .2
        r = np.broadcast_to(r, (*p.shape, 3)).copy()
        v = np.broadcast_to(v, p.shape).copy()
        w = np.broadcast_to(w, p.shape).copy()
        args = [p, r, v, w, xy, count, mass, mu]
        tensors = [torch.tensor(x, requires_grad=True) for x in args]
        vn, wn, s = solve(*tensors, stats=True, table_mu=.32)
        ref_v, ref_w = solve(*args, table_mu=.32)
        np.testing.assert_allclose(vn.detach().numpy(), ref_v, atol=1.e-8)
        np.testing.assert_allclose(wn.detach().numpy(), ref_w, atol=1.e-7)
        loss = vn.square().sum()+.001*wn.square().sum()+s['residual'].sum()
        loss.backward()
        for x in tensors:
            self.assertTrue(x.grad.isfinite().all())
        self.assertGreater(float(tensors[2].grad.abs().sum()), 0.)
        self.assertEqual(float(tensors[0].grad[1].abs().max()), 0.)

    @unittest.skipIf(torch is None, 'Training dependency')
    def test_normal_load_gradient_matches_finite_difference(self):
        a = setup()
        a[2][0, 2] = -.007
        args = [torch.tensor(x, requires_grad=True) for x in a]
        load = solve(*args, stats=True)[2]['normal_impulse'].sum()
        load.backward()
        slope = float(args[2].grad[0, 2])
        self.assertAlmostEqual(slope, -.2, places=7)
        eps = 1.e-6
        a[2][0, 2] += eps
        plus = solve(*a, stats=True)[2]['normal_impulse'].sum()
        a[2][0, 2] -= 2*eps
        minus = solve(*a, stats=True)[2]['normal_impulse'].sum()
        self.assertAlmostEqual(slope, (plus-minus)/(2*eps), places=7)


if __name__ == '__main__':
    unittest.main()
