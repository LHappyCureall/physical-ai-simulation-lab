"""Calibrated synthetic observations with known RGB-D visibility."""
import unittest

import numpy as np

from probe_push.vision import locate


def observation(x=.434, y=-.031, top=.121, yaw=0., tilt=0., occlusion=None):
    """Rasterize a horizontal face and an independent foreground occluder."""
    h, w = 240, 360
    K = np.array([[360., 0., (w-1)/2], [0., 370., (h-1)/2], [0., 0., 1.]])
    pose = np.eye(4)
    c, s = np.cos(tilt), np.sin(tilt)
    pose[:3, :3] = [[c, 0., s], [0., -1., 0.], [s, 0., -c]]
    pose[:3, 3] = [.40 - .6*np.tan(tilt), .01, .72]
    v, u = np.indices((h, w))
    dx, dy = (u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1]
    z = (pose[2, 3]-top)/(c-dx*s)
    xx = pose[0, 3]+z*(c*dx+s)-x
    yy = pose[1, 3]-z*dy-y
    a = xx*np.cos(yaw) + yy*np.sin(yaw)
    b = -xx*np.sin(yaw) + yy*np.cos(yaw)
    mask = (abs(a) <= .05) & (abs(b) <= .04)
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:] = (60, 75, 80)
    rgb[mask] = (232, 188, 36)
    depth = np.where(mask, z, (.72-.10)/(c-dx*s))
    if occlusion is not None:
        arm = occlusion(a, b)
        rgb[arm] = (184, 186, 189)
        depth[arm] = z[arm] - .065
    return rgb, depth, K, pose


class VisionTests(unittest.TestCase):
    def check_pose(self, detection, truth=(.434, -.031, .121), tolerance=.0015):
        self.assertIsNotNone(detection)
        np.testing.assert_allclose([detection[k] for k in ("x", "y", "z")], truth, atol=tolerance)
        self.assertGreater(detection["pixels"], 400)
        self.assertTrue(.4 <= detection["quality"] <= 1.)

    def test_tilt_yaw_translation_and_measured_depth(self):
        for yaw, tilt in [(0., 0.), (.37, .27), (-.65, -.22), (1.48, .31)]:
            with self.subTest(yaw=yaw, tilt=tilt):
                result = locate(*observation(yaw=yaw, tilt=tilt))
                self.check_pose(result)
                self.assertAlmostEqual(result["z"], .121, places=6)
                self.assertGreater(result["quality"], .94)
        self.check_pose(locate(*observation(.36, .04, .119)), (.36, .04, .119))

    def test_occluded_top_anchored_to_visible_edges(self):
        for arm in [lambda a,b: a < -.022, lambda a,b: a > .016,
                    lambda a,b: b >= .016, lambda a,b: abs(a) < .012]:
            for yaw in [0., .4, 1.1]:
                with self.subTest(yaw=yaw):
                    result = locate(*observation(occlusion=arm, yaw=yaw, tilt=.23))
                    self.check_pose(result, tolerance=.0022)
                    self.assertLess(result["quality"], .86)

    def test_clipping_invalid_depth_and_yellow_distractors(self):
        rgb, depth, K, pose = observation(x=.68)
        self.check_pose(locate(rgb, depth, K, pose), (.68, -.031, .121))
        rgb[5:80, 30:130] = (245, 205, 36)  # same color, table height
        rgb[88, 77], depth[88, 77] = (230, 180, 5), .599  # isolated outlier
        depth[::9, ::4] = np.inf
        depth[::5, ::9] = np.nan
        depth[::12, ::7] = 0.
        rgba = np.dstack((rgb, np.full(depth.shape, 255, np.uint8)))
        self.check_pose(locate(rgba, depth[..., None], K, pose), (.68, -.031, .121))

    def test_missing_target_does_not_emit_coordinates(self):
        for hidden in [lambda a,b: a < .029, lambda a,b: abs(a) > .032]:
            self.assertIsNone(locate(*observation(occlusion=hidden)))
        rgb, depth, K, pose = observation()
        self.assertIsNone(locate(None, depth, K, pose))
        self.assertIsNone(locate(rgb, np.full_like(depth, np.nan), K, pose))
        self.assertIsNone(locate(np.zeros_like(rgb), depth, K, pose))
        self.assertIsNone(locate(rgb, np.full_like(depth, .62), K, pose))

    def test_bad_calibration_and_shape(self):
        rgb, depth, K, pose = observation()
        for k, p in [(K, np.eye(4)), (np.zeros_like(K), pose), (K[:2], pose),
                     (K, pose*1.1), (K, np.full_like(pose, np.nan))]:
            with self.assertRaises(ValueError):
                locate(rgb, depth, k, p)
        with self.assertRaises(ValueError):
            locate(rgb, depth[:, :-1], K, pose)
