"""Independent pinhole rasterizations for the four-object tabletop tracker."""
import unittest

import numpy as np

from visual_lab.spec import SHAPES
from visual_lab.vision import locate


XY = np.array([[.69, .056], [.46, -.052], [.786, -.07], [.578, .014]])
PAINT = [(238, 221, 51), (218, 77, 55), (62, 220, 84), (193, 79, 234)]


def render(yaw, tilt=.12, hide=None, pitch=.0023):
    """Ray-cast horizontal faces with a separate, nearer foreground mask."""
    h, w = 180, 320
    K = np.array([[320., 0., 159.5], [0., 336., 89.5], [0., 0., 1.]])
    c, s = np.cos(tilt), np.sin(tilt)
    T = np.eye(4)
    T[:3, :3] = [[c, 0., s], [0., -1., 0.], [s, 0., -c]]
    altitude = K[0, 0]*pitch
    T[:3, 3] = [.62-altitude*np.tan(tilt), 0., .12+altitude]
    v, u = np.indices((h, w))
    dx, dy = (u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1]
    top = altitude / (c-dx*s)
    x = T[0, 3] + top*(c*dx+s)
    y = -top*dy
    rgb = np.full((h, w, 3), (80, 94, 100), np.uint8)
    depth = (altitude+.02) / (c-dx*s)
    for i, ((box, hx, hy), (px, py), color) in enumerate(zip(SHAPES, XY, PAINT)):
        a = (x-px)*np.cos(yaw) + (y-py)*np.sin(yaw)
        b = -(x-px)*np.sin(yaw) + (y-py)*np.cos(yaw)
        mask = ((abs(a) <= hx) & (abs(b) <= hy)) if box else (a*a+b*b <= hx*hx)
        rgb[mask] = color
        depth[mask] = top[mask]
        if hide is not None:
            arm = hide(i, a/hx, b/hy) & (abs(a) < hx+.01) & (abs(b) < hy+.01)
            rgb[arm] = (180, 182, 184)
            depth[arm] = top[arm]-.045
    return rgb, depth, K, T


class TrackingTests(unittest.TestCase):
    def check(self, result, yaw, tolerance=.0015, angle=.04):
        self.assertEqual(result.shape, (4, 4))
        np.testing.assert_allclose(result[:, :2], XY, atol=tolerance)
        self.assertTrue((result[:, 3] <= 1).all() and (result[:, 3] > .3).all())
        np.testing.assert_array_equal(result[1::2, 2], 0.)
        for i, period in ((0, np.pi), (2, np.pi/2)):
            self.assertTrue(-period/2 <= result[i, 2] < period/2)
            error = (result[i, 2]-yaw+period/2) % period - period/2
            self.assertLess(abs(error), angle)

    def test_identity_and_box_symmetries(self):
        for yaw in [0., .37, np.pi/4, -1.31, np.pi/2, 2.93, 6.71]:
            with self.subTest(yaw=yaw):
                result = locate(*render(yaw))
                self.check(result, yaw)
                self.assertTrue((result[:, 3] > .92).all())

    def test_foreground_side_and_split_silhouette(self):
        for hide in (lambda i, a, b: a < -.32, lambda i, a, b: b > .33,
                     lambda i, a, b: abs(a) < .23):
            for yaw in (.1, .74, 1.6):
                with self.subTest(yaw=yaw):
                    result = locate(*render(yaw, hide=hide))
                    self.check(result, yaw, tolerance=.0023, angle=.06)
                    self.assertTrue((result[:, 3] < .9).all())

    def test_noise_invalid_depth_and_table_clutter(self):
        yaw = -.88
        rgb, depth, K, T = render(yaw, tilt=-.18, pitch=.0018)
        rng = np.random.default_rng(33)
        rgb[2:46, 10:90] = PAINT[0]  # correct colour but at table height
        rgb = np.clip(rgb + rng.normal(0, 4, rgb.shape), 0, 255).astype(np.uint8)
        depth += rng.normal(0, .00036, depth.shape)
        depth[::5, ::7] = np.nan
        depth[::9, ::8] = np.inf
        depth[::11, ::12] = 0.
        rgba = np.dstack((rgb, np.full(depth.shape, 255, np.uint8)))
        self.check(locate(rgba, depth[:, :, None], K, T), yaw)

    def test_no_background_depth(self):
        rgb, depth, K, T = render(.57, tilt=0.)
        depth[depth > .737] = np.inf
        rgb[20:23, 25:29] = PAINT[0]  # detached colour island at top height
        depth[20:23, 25:29] = .736
        self.check(locate(rgb, depth, K, T), .57)

    def test_missing_rows_and_calibration(self):
        rgb, d, K, T = render(.3, hide=lambda i, a, b: (i == 2) | ((i == 1) & (a < .8)))
        result = locate(rgb, d, K, T)
        np.testing.assert_array_equal(result[1:3], [[np.nan, np.nan, np.nan, 0.]]*2)
        np.testing.assert_allclose(result[[0, 3], :2], XY[[0, 3]], atol=.0015)
        for image, depth in [(None, d), (rgb, np.zeros_like(d)), (np.zeros_like(rgb), d)]:
            np.testing.assert_array_equal(locate(image, depth, K, T), [[np.nan, np.nan, np.nan, 0.]]*4)
        for bad in [(rgb, d, K, np.eye(4)), (rgb, d, np.zeros_like(K), T), (rgb, d[:-1], K, T)]:
            with self.assertRaises(ValueError):
                locate(*bad)
