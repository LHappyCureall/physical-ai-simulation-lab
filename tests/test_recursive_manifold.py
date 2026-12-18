"""CPU tests for compound supports and oriented tile contact candidates."""
import unittest

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, HEIGHT, FLOOR
from unified_lab.shapes import catalog, offsets

try:
    import torch
    from recursive_lab.manifold import build
except ImportError:
    torch = None


def pair_inputs(k=1):
    p = torch.zeros(1, 2, 3, dtype=torch.double)
    p[..., 2] = FLOOR+HEIGHT/2
    r = torch.eye(3, dtype=p.dtype).expand(1, 2, 3, 3).clone()
    cells = torch.zeros(1, 2, k, 2, dtype=p.dtype)
    valid = torch.ones(1, 2, k, dtype=torch.bool)
    return p, r, cells, valid, *torch.triu_indices(2, 2, offset=1)


@unittest.skipIf(torch is None, 'Optional PyTorch dependency')
class ManifoldTests(unittest.TestCase):
    def test_horizontal_catalog_patches_enclose_center(self):
        layouts = [offsets(a) for a in catalog()]
        padded = np.stack([np.pad(a, ((0, 7-len(a)), (0, 0)), mode='edge') for a in layouts])
        valid = torch.arange(7) < torch.tensor(list(map(len, layouts)))[:, None, None]
        p = torch.zeros(len(layouts), 1, 3, dtype=torch.double)
        p[..., 2] = FLOOR+HEIGHT/2
        r = torch.eye(3, dtype=p.dtype).expand(len(layouts), 1, 3, 3)
        indices = torch.empty(0, dtype=torch.long)
        floor, _, _, gap = build(p, r, torch.from_numpy(padded[:, None]), valid, indices, indices)
        self.assertEqual(tuple(gap.shape), (len(layouts), 0, 4))
        np.testing.assert_allclose(floor[..., 2].numpy(), FLOOR, atol=1.e-12)
        for vertices, shape in zip(floor[:, 0].numpy(), layouts):
            xy = vertices[:, :2]
            self.assertEqual(len(np.unique(xy, axis=0)), 4)
            self.assertLessEqual(ConvexHull(xy).equations[:, 2].max(), 1.e-10)
            d = abs(xy[:, None]-shape)
            self.assertTrue(np.isclose(d, CELL/2).all(-1).any(-1).all())

    def test_asymmetric_lever_and_padding(self):
        p, r, cells, valid, i, j = pair_inputs(7)
        cells.fill_(.4)
        shape = torch.from_numpy(offsets([(0, 0), (1, 0), (0, 1)]))
        cells[0, 0, :3] = shape
        cells[0, 1, 0] = 0.
        valid[0, 0, 3:] = False
        valid[0, 1, 1:] = False
        p[0, 1, :2] = shape[1]+torch.tensor([.024, .005], dtype=p.dtype)
        floor, point, normal, gap = build(p, r, cells, valid, i, j)
        self.assertAlmostEqual(float(gap[0, 0, 0]), -.002)
        self.assertEqual(float(gap[0, 0, 3]), 1.)
        np.testing.assert_allclose(normal[0, 0, 0], [-1., 0., 0.], atol=1.e-12)
        np.testing.assert_allclose(point[0, 0, 0, :2], (shape[1]+p[0, 1, :2])/2, atol=1.e-12)
        arm = point[0, 0, 0]-p[0, 0]
        self.assertGreater(abs(float(torch.linalg.cross(arm, normal[0, 0, 0])[2])), .005)
        self.assertLess(float(floor[..., :2].abs().max()), .1)

    def test_four_parallel_contacts_and_single(self):
        a = pair_inputs(4)
        a[0][0, 1, 0] = .024
        a[2][..., 1] = (torch.arange(4, dtype=torch.double)-1.5)*CELL
        floor, points, normal, gap = build(*a)
        np.testing.assert_allclose(gap, -.002, atol=1.e-12)
        self.assertEqual(len(points[0, 0, :, 1].unique()), 4)
        one, x, n, d = build(*a, single=True)
        torch.testing.assert_close(one[..., 0, :], floor[..., 0, :])
        torch.testing.assert_close(x[..., 0, :], points[..., 0, :])
        torch.testing.assert_close(n[..., 0, :], normal[..., 0, :])
        torch.testing.assert_close(d[..., 0], gap[..., 0])
        self.assertTrue(bool((one[..., 1:, 2] == 1.).all() and (d[..., 1:] == 1.).all()))

    def test_edge_axis_separation_and_tilted_floor(self):
        p, r, cells, valid, i, j = pair_inputs()
        p[0, 1] += torch.tensor([.001, .031, .016], dtype=p.dtype)
        rotation = Rotation.from_euler('xyz', [25, 30, 40], degrees=True).as_matrix()
        r[0, 1] = torch.from_numpy(rotation)
        floor, _, normals, gap = build(p, r, cells, valid, i, j)
        # The six face directions overlap. An edge cross product separates.
        self.assertGreater(float(gap[0, 0, 0]), 0.)
        self.assertAlmostEqual(float(normals[0, 0, 0].norm()), 1.)
        height = p[0, 1, 2].item()-abs(rotation[2]) @ np.array([CELL, CELL, HEIGHT])/2
        self.assertAlmostEqual(float(floor[0, 1, 0, 2]), height)
        self.assertTrue(bool((gap[..., 1:] == 1.).all()))

    def test_position_derivative_and_finite_axis_gradients(self):
        p, r, cells, valid, i, j = pair_inputs()
        p[0, 1, 0] = .023
        r[0, 1] = torch.from_numpy(Rotation.from_euler('xyz', [.23, .45, .12]).as_matrix())
        for t in (p, r, cells):
            t.requires_grad_()
        floor, point, normal, gap = build(p, r, cells, valid, i, j)
        grad = torch.autograd.grad(gap.sum(), p, retain_graph=True)[0]
        torch.testing.assert_close(grad[0, 0], normal[0, 0, 0])
        torch.testing.assert_close(grad[0, 1], -normal[0, 0, 0])
        (gap.sum()+point.square().sum()+floor.square().sum()+normal.sum()).backward()
        for t in (p, r, cells):
            self.assertTrue(bool(t.grad.isfinite().all()))
            self.assertGreater(float(t.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
