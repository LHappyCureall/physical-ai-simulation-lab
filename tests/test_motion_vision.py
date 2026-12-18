"""Ray-cast two tags without the SDK and verify the camera convention."""
import unittest
import numpy as np

from scene_lab.motion_vision import detect


def render(yaw=.4, pitch=.2):
    K = np.array([[480., 0., 160.], [0., 470., 100.], [0., 0., 1.]])
    T = np.eye(4)
    c, s = np.cos(pitch), np.sin(pitch)
    T[:3, :3] = [[1., 0., 0.], [0., -s, c], [0., -c, -s]]
    center = np.array([.14, -.06, .4])
    T[:3, 3] = center - .9*T[:3, 2]
    tangent = np.array([np.cos(yaw), np.sin(yaw), 0.])
    normal = np.array([np.sin(yaw), -np.cos(yaw), 0.])
    truth = center + np.array([[-.101], [.101]])*tangent
    v, u = np.indices((200, 320))
    rays = np.stack((u+.5, v+.5, np.ones_like(u)), -1) @ (T[:3, :3] @ np.linalg.inv(K)).T
    depth = ((center - T[:3, 3]) @ normal)/(rays @ normal)
    xyz = T[:3, 3] + depth[..., None]*rays
    rgb = np.full((*depth.shape, 3), (75, 93, 126), np.uint8)
    for p, color in zip(truth, [(225, 55, 40), (21, 115, 31)]):
        hit = (np.abs((xyz-p) @ tangent) < .015) & (np.abs(xyz[..., 2]-p[2]) < .015)
        rgb[hit] = color
    return rgb, depth, K, T, truth


class MotionVisionTest(unittest.TestCase):
    def test_oblique_rgbd(self):
        for yaw, pitch in [(0., 0.), (.52, .2), (-.61, .34)]:
            rgb, depth, K, T, truth = render(yaw, pitch)
            np.testing.assert_allclose(detect(rgb, depth, K, T), truth, atol=.001)

    def test_partial_depth_loss_rgba_and_distractors(self):
        rgb, depth, K, T, truth = render()
        rgba = np.dstack((rgb, np.full(depth.shape, 255, np.uint8)))
        rgba[72:76, 100:104, :3] = (230, 8, 4)
        rgba[41:48, 60:95, :3] = (2, 181, 15)
        depth = np.round(depth, 4)
        depth[::4, ::3] = np.nan
        depth[::4, 1::3] = .5
        np.testing.assert_allclose(detect(rgba, depth, K, T), truth, atol=.001)

    def test_abstains_on_missing_or_duplicate_colour(self):
        rgb, depth, K, T, truth = render(0., 0.)
        rgb[:, 160:] = 0
        points = detect(rgb, depth, K, T)
        self.assertTrue(np.isnan(points[1]).all())
        np.testing.assert_allclose(points[0], truth[0], atol=.001)
        rgb[25:41, 260:276] = (223, 25, 21)
        self.assertTrue(np.isnan(detect(rgb, depth, K, T)).all())
        self.assertTrue(np.isnan(detect(rgb, depth*0, K, T)).all())

    def test_wrong_dimensions_and_units(self):
        rgb, depth, K, T, _ = render()
        with self.assertRaises(ValueError):
            detect(rgb, depth.astype(np.uint16), K, T)
        with self.assertRaises(ValueError):
            detect(rgb, depth[:, 1:], K, T)
        with self.assertRaises(ValueError):
            detect(rgb, depth, K, T.T)
