"""CPU tests for unilateral Newton–Krylov projection and the independent SAT audit."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from constrained_lab.contact import RADIUS, solve
from constrained_lab.overlap import HALF, measure
from pose_lab.geometry import FLOOR

try:
    import torch
except ImportError:
    torch = None


def scene(p):
    p = np.asarray(p, float)
    r = np.broadcast_to(np.eye(3), (*p.shape, 3)).copy()
    cells = np.zeros((*p.shape[:-1], 7, 2))
    return p, r, cells, np.full(p.shape[:-1], .2), np.ones(p.shape[:-1])


class ContactTests(unittest.TestCase):
    def test_rotated_compound_support_and_padding(self):
        a = scene([[.48, -.5, .04], [.7, .2, .01]])
        p, r, xy, _, valid = a
        valid[1] = 0
        xy[0, :2] = [[-.026, 0.], [0., .026]]
        r[0] = Rotation.from_euler('xyz', [.53, -.72, .23]).as_matrix()
        corners = np.array(np.meshgrid(*[[-h, h] for h in HALF])).reshape(3, -1).T
        vertices = (corners[None]+np.column_stack((xy[0], np.zeros(7)))[:, None])@r[0].T
        x, report = solve(*a, stats=True)
        points = vertices.reshape(-1, 3)+x[0]
        np.testing.assert_allclose([points[:, 0].max(), points[:, 1].min(), points[:, 2].min()],
                                   [.38, -.38, FLOOR], atol=1e-12)
        self.assertEqual(report['wall_after_m'], 0.)
        np.testing.assert_array_equal(x[1], p[1])
        free = solve(*a, arena=False)
        np.testing.assert_array_equal(free[:, :2], p[:, :2])
        self.assertAlmostEqual(free[0, 2], x[0, 2])

    def test_two_mass_solution_and_padding(self):
        a = scene([[0., 0., .25], [.021, 0., .25], [.022, 0., .25]])
        p, _, _, mass, valid = a
        mass[:] = [.12, .29, 0.]
        valid[2] = 0.
        k = np.array([.8, .6, 1.])
        x = solve(*a, k, newton=1, krylov=2)
        impulse = (2*RADIUS-.021)/(1/k[:2].sum()+np.reciprocal(mass[:2]).sum())
        expected = p.copy()
        expected[:2, 0] += np.array([-impulse, impulse])/mass[:2]
        np.testing.assert_allclose(x, expected, atol=1e-12)
        np.testing.assert_array_equal(solve(*a, k, pairs=False), p)
        np.testing.assert_array_equal(solve(*a, k, newton=0), p)

    def test_preconditioner_reduces_one_step_residual(self):
        a = scene([[-.2, 0., .09], [0., 0., .08], [.21, 0., .093]])
        k = np.array([.5, 1.5, .75])
        norms = []
        for enabled in [False, True]:
            _, stats = solve(*a, k, precondition=enabled, newton=1, krylov=1, stats=True)
            norms.append(stats['linear_residual'])
        self.assertGreater(norms[0], .01)
        self.assertLess(norms[1], 1.e-12)

    @unittest.skipIf(torch is None, 'Optional training dependency')
    def test_batched_torch_numpy_and_unrolled_gradients(self):
        p = np.array([[0., .03, .25], [.019, .038, .245], [.1, -.05, .19]])
        a = scene(np.broadcast_to(p, (2, 3, 3, 3)).copy())
        k = np.full_like(a[-1], .91)
        inputs = [torch.tensor(x, requires_grad=True) for x in (*a, k)]
        x, stats = solve(*inputs, stats=True)
        y, ref = solve(*a, k, stats=True)
        np.testing.assert_allclose(x.detach().numpy(), y, atol=1.e-9)
        for key, value in stats.items():
            np.testing.assert_allclose(value.detach().numpy(), ref[key], atol=1.e-9)
        x.square().sum().backward()
        for v in inputs:
            self.assertTrue(v.grad.isfinite().all())
        for i in (0, 3, 5):
            self.assertGreater(float(inputs[i].grad.abs().sum()), 0.)

    @unittest.skipIf(torch is None, 'Optional training dependency')
    def test_zero_residual_and_coincident_centers(self):
        a = scene([[[0., 0., .2], [.19, 0., .2]], [[0., 0., .2], [0., 0., .2]]])
        args = [torch.tensor(x, dtype=torch.float32, requires_grad=True) for x in a]
        x, stats = solve(*args, stats=True)
        (x.square().sum()+sum(v.sum() for v in stats.values())).backward()
        self.assertGreater(float((x[1, 0]-x[1, 1]).detach().norm()), .03)
        for v in args:
            self.assertTrue(v.grad.isfinite().all())


class SATTests(unittest.TestCase):
    @staticmethod
    def poses():
        p = np.zeros((1, 20, 3, 7))
        p[..., 6] = 1.
        p[..., 1, 0] = .04
        p[..., 2, 0] = .3
        return p

    def test_stride_threshold_and_unique_pairs(self):
        p = self.poses()
        p[0, 9, 1, 0] = .021
        p[0, 19, 1, 0] = .020
        shape = np.array([[0., 0.], [0., .026]])
        a = measure(p, [shape]*3)
        self.assertEqual(a['pair_samples'], 6)
        self.assertEqual(a['overlapping_pairs'], 1)
        self.assertAlmostEqual(a['fraction_over_5mm'], 1/6)
        self.assertAlmostEqual(a['peak_mm'], 6)
        self.assertEqual(measure(p, [shape]*3, stride=1)['pair_samples'], 60)

    def test_yaw_and_edge_only_separation(self):
        p = self.poses()[:, :10, :2]
        shape = [np.zeros((1, 2))]*2
        p[0, 9, 1, 0] = .021
        p[0, 9, 1, 3:] = Rotation.from_euler('z', 45, degrees=True).as_quat()
        self.assertAlmostEqual(measure(p, shape)['peak_mm'], 13*(1+np.sqrt(2))-21)
        # All six face normals overlap here. A cross-product axis separates.
        p[0, 9, 1, :3] = [.001, .031, .016]
        p[0, 9, 1, 3:] = Rotation.from_euler('xyz', [25, 30, 40], degrees=True).as_quat()
        self.assertEqual(measure(p, shape)['peak_mm'], 0.)


if __name__ == '__main__':
    unittest.main()
