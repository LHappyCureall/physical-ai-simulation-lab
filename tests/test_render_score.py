"""Check voxel rendering against independent ray intersections of whole solids."""

import unittest

import numpy as np

from scene_lab.render_score import held_iou, silhouette


ORIGIN = np.array([-.24, -.18, .012])
PITCH = .012
BOXES = [
    ((4, 3, 1), (8, 23, 12)),
    ((8, 19, 1), (26, 23, 12)),
    ((22, 3, 1), (26, 19, 12)),
    ((8, 3, 1), (22, 7, 12)),  # hollow prism
    ((31, 8, 5), (34, 12, 19)),
]


def camera(eye):
    """Generate depth of the boxes and an infinite Z=0 ground plane."""
    h, w = 140, 192
    eye = np.asarray(eye)
    fwd = (0., 0., .09) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1] if abs(fwd[2]) < .99 else [0, 1, 0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, np.cross(fwd, right), fwd])
    T[:3, 3] = eye
    K = np.array([[193., 0., 95.8], [0., 188., 70.1], [0., 0., 1.]])
    y, x = np.indices((h, w))
    rays = np.stack([(x+.5-95.8)/193, (y+.5-70.1)/188, np.ones((h, w))], axis=2) @ T[:3, :3].T
    ground = np.where(rays[..., 2] < 0, -eye[2]/rays[..., 2], np.inf)
    depth = ground.copy()
    for box in BOXES:
        lo, hi = np.asarray(box)*PITCH + ORIGIN - eye
        t0, t1 = lo/rays, hi/rays
        near = np.min([t0, t1], axis=0).max(axis=2)
        far = np.max([t0, t1], axis=0).min(axis=2)
        depth = np.where((near <= far) & (near > 0), np.minimum(depth, near), depth)
    return dict(T=T, K=K, depth=depth.astype(np.float32)), depth < ground


class RenderScoreTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((40, 30, 24), bool)
        for lo, hi in BOXES:
            self.grid[tuple(slice(a, b) for a, b in zip(lo, hi))] = True

    def test_ray_projection_and_cavity(self):
        for eye in [(0., 0., .88), (.53, -.66, .34), (-.41, .36, .64)]:
            frame, target = camera(eye)
            self.assertTrue(target.any())
            predicted = silhouette(self.grid, frame, ORIGIN, PITCH)
            self.assertEqual(predicted.dtype, np.bool_)
            np.testing.assert_array_equal(predicted, target)
            # The predicted mask must never read the measured depths.
            frame["depth"][:] = np.nan
            np.testing.assert_array_equal(silhouette(self.grid, frame, ORIGIN, PITCH), predicted)

    def test_unweighted_views(self):
        a, _ = camera((0., 0., .88))
        b, _ = camera((.53, -.66, .34))
        self.assertEqual(held_iou(self.grid, [a, b], ORIGIN, PITCH), 1.)
        b["depth"][:] = np.inf
        self.assertEqual(held_iou(self.grid, [a, b], ORIGIN, PITCH), .5)
        empty = np.zeros_like(self.grid)
        self.assertEqual(held_iou(empty, [b], ORIGIN, PITCH), 1.)
        with self.assertRaises(ValueError):
            held_iou(empty, [], ORIGIN, PITCH)

    def test_floor_cutoff_and_parallel_rays(self):
        T = np.diag([1., -1., -1., 1.])
        T[2, 3] = 1.
        K = np.array([[80., 0., 2.5], [0., 80., 2.5], [0., 0., 1.]])
        frame = dict(K=K, T=T, depth=np.full((5, 5), .995))
        g = np.zeros((1, 1, 2), bool)
        g[0, 0, 0] = True
        origin = (-.005, -.005, 0.)
        self.assertFalse(silhouette(g, frame, origin, .01).any())
        self.assertEqual(held_iou(g, [frame], origin, .01), 1.)
        g[0, 0, 1] = True
        frame["depth"][2, 2] = .98
        self.assertEqual(held_iou(g, [frame], origin, .01), 1.)
        self.assertFalse(silhouette(g, frame, (0., 0., 1.1), .01).any())
