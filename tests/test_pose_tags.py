"""Ray-cast synthetic frames test coordinate tags without importing Isaac Sim."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, HEIGHT, CELLS, FLOOR
from pose_lab.tags import encode, estimate


def scene(lut=None):
    height, width = 224, 320
    center = np.array([.32, -.16])
    K = np.array([[444., 0., 20.5], [0., 444., 43.5], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.24
    y, x = np.indices((height, width))
    depth = np.full((height, width), T[2, 3]-FLOOR)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1)@np.linalg.inv(K).T@T[:3, :3].T
    linear = np.zeros_like(rays)
    truth = np.empty((3, 7))
    for i, (cells, angles) in enumerate(zip(CELLS, ((32, -20, 43), (140, -54, 80), (88, 9, 22)))):
        R = Rotation.from_euler('xyz', angles, degrees=True)
        truth[i, :3] = [(i-1)*.143, .03*(i-1)**2, .21+i*.04]
        truth[i, 3:] = R.as_quat()
        origin = (T[:3, 3]-truth[i, :3]-np.r_[center, 0.])@R.as_matrix()
        direction = rays@R.as_matrix()
        half = np.array([CELL, CELL, HEIGHT])/2
        for p in cells:
            a = (np.r_[p, 0.]-half-origin)/direction
            b = (np.r_[p, 0.]+half-origin)/direction
            start = np.minimum(a, b).max(-1)
            mask = (start < np.maximum(a, b).min(-1)) & (start < depth)
            depth[mask] = start[mask]
            linear[mask] = encode(i, origin+start[mask, None]*direction[mask])
    if lut is None:
        rgb = 255*np.where(linear <= .0031308, linear*12.92, 1.055*linear**(1/2.4)-.055)
    else:
        rgb = np.stack([np.interp(linear[..., i], np.arange(65)/64, lut[:, i])
                        for i in range(3)], axis=-1)
    return (np.rint(rgb).astype('uint8'), depth.astype('f'), K, T, center), truth


class DenseFiducials(unittest.TestCase):
    def check_pose(self, poses, truth):
        self.assertTrue(np.isfinite(poses).all())
        err = np.linalg.norm(poses[:, :3]-truth[:, :3], axis=-1)*1000
        self.assertLess(err.max(), .65)
        angular = Rotation.from_quat(poses[:, 3:]).inv()*Rotation.from_quat(truth[:, 3:])
        self.assertLess(np.rad2deg(angular.magnitude()).max(), 1.2)

    def test_tumbling(self):
        inputs, truth = scene()
        self.check_pose(estimate(*inputs), truth)

    def test_calibration_and_partial_visibility(self):
        lut = np.rint((np.arange(65)[:, None]/64)**[.75, .82, .65]*230+8).astype('uint8')
        inputs, truth = scene(lut)
        rgb, depth, K, T, center = inputs
        depth[::5] = np.nan
        rgb[::7] = [145, 120, 86]
        self.check_pose(estimate(rgb, depth, K, T, center, lut), truth)

    def test_missing(self):
        inputs, _ = scene()
        rgb, depth, K, T, center = inputs
        self.assertTrue(np.isnan(estimate(rgb*0, depth, K, T, center)).all())
        self.assertTrue(np.isnan(estimate(rgb, depth*0, K, T, center)).all())
        self.assertTrue(np.isnan(estimate(None, None, K, T, center)).all())
        with self.assertRaises(ValueError):
            estimate(rgb, depth[:, 1:], K, T, center)
        with self.assertRaises(ValueError):
            estimate(rgb, depth, K, T, center, np.zeros((65, 3)))
