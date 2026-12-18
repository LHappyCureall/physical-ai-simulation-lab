"""Independent ray-sphere renders for the causal V14 camera observer."""
import unittest

import numpy as np

from graph_lab.camera import locate, observe


CENTER = np.array([.62, .01])
Z = .128
ATTRS = np.array([[.16, .028, 0], [.2, .026, 1], [.22, .028, 2], [.25, .030, 0]])
PALETTE = np.array([[1., .72, .015], [.95, .045, .025], [.025, .74, .09], [.48, .04, .88]])
XY = np.array([[-.13, -.052], [-.048, .05], [.007, .05], [.16, -.026]])
K = np.array([[320., 0, 159.5], [0, 336., 89.5], [0, 0, 1.]])


def render(xy, angle=.12):
    c, s = np.cos(angle), np.sin(angle)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, -1, 0], [s, 0, -c]]
    T[:3, 3] = [CENTER[0]-(.92-Z)*np.tan(angle), CENTER[1], .92]
    v, u = np.indices((180, 320))
    dx, dy = (u-159.5)/320, (v-89.5)/336
    rays = np.stack((c*dx+s, -dy, s*dx-c), -1)
    a = (rays*rays).sum(-1)
    depth = (.1-.92)/rays[..., 2]
    rgb = np.full((180, 320, 3), [45, 50, 55], np.uint8)
    for i, ((x, y), (_, r, _)) in enumerate(zip(xy+CENTER, ATTRS)):
        delta = np.array([x, y, Z])-T[:3, 3]
        b = rays@delta
        discriminant = b*b-a*(delta@delta-r*r)
        t = (b-np.sqrt(np.maximum(discriminant, 0)))/a
        visible = (discriminant >= 0) & (t < depth)
        depth[visible] = t[visible]
        rgb[visible] = (215*PALETTE[i]**.45+16).astype(np.uint8)
    return rgb, depth.astype('f'), T


def sequence(shifts):
    frames = [render(XY+[d, 0]) for d in shifts]
    return np.stack([x[0] for x in frames]), np.stack([x[1] for x in frames]), frames[0][2]


class CameraTests(unittest.TestCase):
    def test_pinhole_tilt_and_touching_spheres(self):
        for tilt in (0., .12, -.15):
            rgb, depth, T = render(XY, tilt)
            result = locate(rgb, depth, K, T, CENTER, Z, ATTRS, PALETTE)
            np.testing.assert_allclose(result, XY, atol=1e-6)

    def test_half_occluded_with_depth_noise_and_colour_clutter(self):
        rgb, depth, T = render(XY, 0.)
        rng = np.random.default_rng(2026)
        depth += rng.normal(0, .0004, depth.shape)
        rgb[0:35, 90:180] = [240, 40, 50]  # red paint on the table
        rgb[:, :107] = [140, 140, 140]     # cut through the yellow sphere
        depth[:, :107] = .62
        depth[::7, ::3] = np.inf
        depth[::4, ::5] = np.nan
        depth[::9, ::7] = 0
        result = locate(rgb, depth, K, T, CENTER, Z, ATTRS, PALETTE)
        np.testing.assert_allclose(result, XY, atol=.00035)

    def test_velocity_reversal_is_causal(self):
        rgb, d, T = sequence([0., .01, .02, .01, 0.])
        ticks = np.arange(5)*8
        args = 240, K, T, CENTER, Z, ATTRS, PALETTE
        full, valid = observe(rgb, d, ticks, *args)
        prefix, _ = observe(rgb[:3], d[:3], ticks[:3], *args)
        np.testing.assert_array_equal(prefix, full[:3])
        self.assertFalse(valid[0].any())
        self.assertTrue(valid[1:].all())
        np.testing.assert_allclose(full[1:, :, 2], np.repeat([.3, .3, -.3, -.3], 4).reshape(4, 4),
                                   atol=1e-5)
        np.testing.assert_allclose(full[1:, :, 3], 0, atol=1e-5)

    def test_reacquisition_and_dropped_frames(self):
        rgb, d, T = sequence([0., .01, .02, .03, .04, .05])
        d[2] = np.nan
        tracks, valid = observe(rgb, d, [0, 8, 16, 24, 32, 56], 240, K, T, CENTER, Z, ATTRS, PALETTE)
        np.testing.assert_equal(valid.all(1), [False, True, False, False, True, False])
        self.assertTrue(np.isnan(tracks[2]).all())
        self.assertTrue(np.isnan(tracks[3, :, 2:]).all())

    def test_needs_both_modalities_and_calibration(self):
        rgb, d, T = render(XY)
        for image, depth in [(np.zeros_like(rgb), d), (rgb, np.full_like(d, .77))]:
            self.assertTrue(np.isnan(locate(image, depth, K, T, CENTER, Z, ATTRS, PALETTE)).all())
        with self.assertRaises(ValueError):
            locate(rgb, d, K, np.eye(4), CENTER, Z, ATTRS, PALETTE)
        with self.assertRaises(ValueError):
            observe([rgb]*2, [d]*2, [2, 2], 240, K, T, CENTER, Z, ATTRS, PALETTE)
