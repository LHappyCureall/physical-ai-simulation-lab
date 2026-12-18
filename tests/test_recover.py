"""Independent CPU ray/box intersections supply calibrated test observations."""
import unittest

import numpy as np

from asset_lab.catalog import generate
from asset_lab.recover import fit


def render(objects, eye, target, up):
    h, w = 270, 480
    K = np.array([[397., 0., 244.], [0., 396., 133.], [0., 0., 1.]])
    eye = np.array(eye, float)
    look = target-eye
    look /= np.linalg.norm(look)
    right = np.cross(look, up)
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((right, np.cross(look, right), look))
    T[:3, 3] = eye
    v, u = np.indices((h, w))
    rays = np.stack(((u+.5-K[0, 2])/K[0, 0], (v+.5-K[1, 2])/K[1, 1], np.ones_like(u)))
    rays = (T[:3, :3] @ rays.reshape(3, -1)).reshape(3, h, w)
    depth = -eye[2] / rays[2]
    for body, x, y in objects:
        for box in body.boxes:
            ctr = np.asarray(box.center) + [x, y, 0.] - eye
            radius = np.asarray(box.size)/2
            first, last = 0., depth
            for k in range(3):
                t1, t2 = (ctr[k]-radius[k])/rays[k], (ctr[k]+radius[k])/rays[k]
                first = np.maximum(first, np.minimum(t1, t2))
                last = np.minimum(last, np.maximum(t1, t2))
            depth = np.where(first <= last, first, depth)

    # Identical colors, sub-millimeter noise and samples with no valid return.
    depth += np.random.default_rng(9).normal(0, .0003, depth.shape)
    depth[::17, ::8], depth[::23, ::13], depth[::29, ::11] = np.nan, np.inf, 0.
    return dict(rgb=np.full((h, w, 3), 128, np.uint8), depth=depth.astype(np.float32), K=K, T=T)


class RecoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.objects = [
            (generate("shelving", 1.04, .38, 1.43), -1.34, .19),
            (generate("crate", .53, .42, .35), -.16, -.17),
            (generate("worktable", 1.47, .66, .78), 1.06, .05),  # 22 cm gap from the crate
        ]
        cls.top = render(cls.objects, (0, 0, 5.4), (0, 0, 0), (0, 1, 0))
        cls.oblique = render(cls.objects, (.78, -4.7, 3.52), (0, 0, .54), (0, 0, 1))

    def test_hidden_dimensions_and_positions(self):
        bodies = fit([self.oblique, self.top])
        self.assertEqual([r["kind"] for r in bodies], ["crate", "worktable", "shelving"])
        self.assertEqual(bodies, fit([self.top, self.oblique]))
        for body, x, y in self.objects:
            result = next(r for r in bodies if r["kind"] == body.kind)
            np.testing.assert_allclose([result["width"], result["depth"]],
                                       [body.width, body.depth], atol=.014)
            np.testing.assert_allclose([result["x"], result["y"]], [x, y], atol=.007)
            self.assertAlmostEqual(result["height"], body.height, delta=.001)

    def test_no_fabricated_objects(self):
        incomplete = render(self.objects[1:], (0, 0, 5.4), (0, 0, 0), (0, 1, 0))
        for frames in ([], [incomplete], [dict(self.top, depth=np.full_like(self.top["depth"], 5.4))],
                       [dict(self.top, K=np.zeros((3, 3)))], [dict(self.top, T=np.eye(4))],
                       [dict(self.top, rgb=self.top["rgb"][:-1])]):
            with self.assertRaises(ValueError):
                fit(frames)

    def test_changed_order_and_placement(self):
        shelf, crate, table = (obj[0] for obj in self.objects)
        scene = [(table, -1.09, -.04), (shelf, .45, .18), (crate, 1.54, .26)]
        frames = [render(scene, (0, 0, 5.9), (0, 0, 0), (0, 1, 0)),
                  render(scene, (-.6, -5.2, 3.25), (0, 0, .62), (0, 0, 1))]
        found = {r["kind"]: r for r in fit(frames)}
        for body, x, y in scene:
            r = found[body.kind]
            np.testing.assert_allclose([r["x"], r["y"]], [x, y], atol=.007)
