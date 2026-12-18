"""Synthetic pinhole tests with a ray/box renderer independent of registration."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from unified_lab.vision import scan, estimate
from pose_lab.geometry import CELL, COLORS, HEIGHT, FLOOR


GRIDS = (
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1)],
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 1)],
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 3)],
)
CELLS = tuple((g-np.mean(g, axis=0))*CELL for g in GRIDS)


def render(rotations=np.zeros((3, 3)), distant=False):
    w, h = 640, 360
    K = np.array([[640., 0., 319.5], [0., 640., 179.5], [0., 0., 1]])
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [.62, 0., .92]
    centers = np.array([[.412, .019, .116], [.594, -.044, .116], [.836, .026, .116]])
    if distant:
        K[0, 0] = K[1, 1] = 704*8.
        T[2, 3] = 8.15
        # Simulate one off-axis tile of a large overhead camera.
        K[:2, 2] += [704*1.5, -704*.534]
        T[:2, 3] += [1.5, .534]
        centers[:, 2] = [.213, .193, .236]
    angles = Rotation.from_euler('xyz', rotations, degrees=True)
    truth = np.column_stack((centers, angles.as_quat()))
    rgb = np.zeros((h, w, 3), np.uint8)
    y, x = np.indices((h, w))
    rays = np.stack((x, y, np.ones_like(x)), -1) @ (T[:3, :3]@np.linalg.inv(K)).T
    depth = (FLOOR-T[2, 3])/rays[..., 2]
    half = .5*np.array([CELL, CELL, HEIGHT])
    for cells, center, R, color in zip(CELLS, centers, angles.as_matrix(), COLORS):
        # Trace through the compound shape in its local coordinates.
        p = K@T[:3, :3].T@(center-T[:3, 3])
        u, v = np.rint(p[:2]/p[2]).astype(int)
        roi = np.s_[v-72:v+72, u-72:u+72]
        origin = (T[:3, 3]-center)@R
        direction = rays[roi]@R
        for cell in cells:
            delta = np.r_[cell, 0.]-origin
            with np.errstate(divide='ignore'):
                lo, hi = (delta-half)/direction, (delta+half)/direction
            entry = np.minimum(lo, hi).max(-1)
            leave = np.maximum(lo, hi).min(-1)
            mask = (entry < leave) & (entry < depth[roi])
            depth[roi][mask] = entry[mask]
            rgb[roi][mask] = (color**(1/2.2)*240).astype(np.uint8)
    return rgb, depth.astype('f'), K, T, truth


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = scan(*render()[:-1])

    def assert_registered(self, scene, tabletop=False):
        *inputs, truth = scene
        pose = estimate(*inputs, self.cells, tabletop=tabletop)
        self.assertTrue(np.isfinite(pose).all())
        np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1., atol=1e-8)
        d = np.linalg.norm(pose[:, :3]-truth[:, :3], axis=1)
        angle = (Rotation.from_quat(pose[:, 3:]).inv()*Rotation.from_quat(truth[:, 3:])).magnitude()
        self.assertLess(d.max(), .001)
        self.assertLess(np.rad2deg(angle.max()), 2.)

    def test_grid_from_pixels(self):
        for actual, target in zip(self.cells, CELLS):
            np.testing.assert_allclose(actual, target, atol=1e-10)
        rgb, depth, K, T, _ = render()
        with self.assertRaises(ValueError):
            scan(rgb*0, depth, K, T)

    def test_upright_and_flipped(self):
        self.assert_registered(render([[0, 0, 179], [0, 0, -58], [0, 0, 93]]), True)
        self.assert_registered(render([[180, 0, 65], [0, 180, -51], [180, 0, 178]], True))

    def test_tumbling_and_edge_standing(self):
        self.assert_registered(render([[34, 55, 79], [85, -38, 163], [72, 45, -26]], True))
        self.assert_registered(render([[0, -90, -32], [-90, 0, 16], [90, 0, -24]], True))

    def test_occlusion(self):
        rgb, depth, K, T, truth = render([[34, 55, 79], [85, -38, 163], [72, 45, -26]], True)
        v, u = np.where(np.any(rgb[:, :220], axis=-1))
        cut = u < np.quantile(u, .12)
        rgb[v[cut], u[cut]] = 0
        depth[v[cut], u[cut]] = 0.
        self.assert_registered((rgb, depth, K, T, truth))

    def test_missing_body(self):
        rgb, depth, K, T, _ = render()
        depth[:, :220] = np.nan
        got = estimate(rgb, depth, K, T, self.cells)
        self.assertTrue(np.isnan(got[0]).all())
        self.assertTrue(np.isfinite(got[1:]).all())


if __name__ == '__main__':
    unittest.main()
