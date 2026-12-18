"""Synthetic pinhole tests with a ray/box renderer independent of registration."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.camera import estimate
from pose_lab.geometry import CELLS, CELL, COLORS, HEIGHT, FLOOR


def render(degrees, tilt=0., shifted=False):
    w, h = 640, 360
    K = np.array([[640., 0., 319.5], [0., 640., 179.5], [0., 0., 1]])
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [.62, 0., .92]
    if shifted:
        K[:2, 2] += [6., -4.]
        T[:3, :3] = T[:3, :3]@Rotation.from_euler('xy', [3., 4.], degrees=True).as_matrix()
    centers = np.array([[.446, .019, .116], [.594, -.044, .116], [.756, .026, .116]])
    centers[:, 2] += abs(tilt)*.0016
    angles = Rotation.from_euler('xyz', [[tilt, -tilt, yaw] for yaw in degrees], degrees=True)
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


class PoseCameraTests(unittest.TestCase):
    def assert_registered(self, scene):
        *inputs, truth = scene
        pose = estimate(*inputs)
        self.assertTrue(np.isfinite(pose).all())
        np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1., atol=1e-8)
        d = np.linalg.norm(pose[:, :3]-truth[:, :3], axis=1)
        angle = (Rotation.from_quat(pose[:, 3:]).inv()*Rotation.from_quat(truth[:, 3:])).magnitude()
        self.assertLess(d.max(), .001)
        self.assertLess(np.rad2deg(angle.max()), 2.)

    def test_full_yaw_and_asymmetric_identity(self):
        for yaw in ([0, 0, 0], [-179, 93, 179.7], [43, -56, 128], [125, 178, -72]):
            with self.subTest(yaw=yaw):
                self.assert_registered(render(yaw))

    def test_nonzero_tilt_and_calibrated_camera(self):
        for tilt in [2., 18.]:
            with self.subTest(tilt=tilt):
                self.assert_registered(render([119., -35., 73.], tilt=tilt, shifted=True))

    def test_missing_channels_and_missing_body(self):
        rgb, depth, K, T, _ = render([-45, 12, 79])
        self.assertTrue(np.isnan(estimate(rgb, np.zeros_like(depth), K, T)).all())
        self.assertTrue(np.isnan(estimate(np.zeros_like(rgb), depth, K, T)).all())
        depth[:, :240] = np.nan
        got = estimate(rgb, depth[..., None], K, T)
        self.assertTrue(np.isnan(got[0]).all())
        self.assertTrue(np.isfinite(got[1:]).all())

    def test_invalid_calibration(self):
        rgb, depth, K, T, _ = render([0, 0, 0])
        with self.assertRaises(ValueError):
            estimate(rgb, depth, K, np.eye(4))
        with self.assertRaises(ValueError):
            estimate(rgb, depth[1:], K, T)

    def test_large_occlusion_is_rejected(self):
        rgb, depth, K, T, _ = render([70., 0., -45.])
        v, u = np.where(rgb[:, :230, 0] > 0)
        blocked = u <= np.quantile(u, .30)
        rgb[v[blocked], u[blocked]] = 0
        depth[v[blocked], u[blocked]] = .69
        got = estimate(rgb, depth, K, T)
        self.assertTrue(np.isnan(got[0]).all())
        self.assertTrue(np.isfinite(got[1:]).all())


if __name__ == '__main__':
    unittest.main()
