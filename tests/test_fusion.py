"""Analytic pinhole depth scenes independent of Isaac Sim and the carver."""

import unittest

import numpy as np

from scene_lab.fusion import carve


# (min, max) corners of an open container with 18 mm walls, a supported
# overhang and a small, disconnected block. No category information in pixels.
BOXES = (
    ((-.28, -.16, 0.), (.024, .16, .018)),
    ((-.28, -.16, 0.), (-.262, .16, .16)),
    ((.006, -.16, 0.), (.024, .16, .16)),
    ((-.28, -.16, 0.), (.024, -.142, .16)),
    ((-.28, .142, 0.), (.024, .16, .16)),
    ((.080, -.10, 0.), (.104, .100, .144)),
    ((.080, -.10, .144), (.264, .100, .168)),
    ((.304, .160, 0.), (.336, .192, .032)),
)
ORIGIN, SHAPE, PITCH = (-.4, -.32, -.016), (100, 80, 44), .008


def render(eye):
    """Intersect pixel rays with the ground and each closed slab interval."""
    h, w = 256, 320
    K = np.array([[270., 0., 162.], [0., 269., 126.], [0., 0., 1.]])
    eye = np.asarray(eye, float)
    forward = [0., 0., .08] - eye
    forward /= np.linalg.norm(forward)
    up = [0., 1., 0.] if abs(forward[2]) > .99 else [0., 0., 1.]
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    T[:3, 3] = eye
    v, u = np.indices((h, w))
    rays = np.stack(((u+.5-162)/270, (v+.5-126)/269, np.ones_like(u)))
    rays = (T[:3, :3] @ rays.reshape(3, -1)).reshape(3, h, w)
    with np.errstate(divide="ignore"):
        depth = np.where(rays[2] < 0, -eye[2]/rays[2], np.inf)
        for lo, hi in BOXES:
            near, far = 0., depth
            for i, direction in enumerate(rays):
                a, b = (lo[i]-eye[i])/direction, (hi[i]-eye[i])/direction
                near = np.maximum(near, np.minimum(a, b))
                far = np.minimum(far, np.maximum(a, b))
            depth = np.where(near <= far, near, depth)
    return dict(K=K, T=T, depth=depth.astype(np.float32),
                rgb=np.zeros((h, w, 3), dtype=np.uint8))


def truth():
    xyz = np.moveaxis(np.indices(SHAPE), 0, -1)
    centers = ORIGIN + (xyz+.5)*PITCH
    return np.logical_or.reduce([np.all((lo < centers) & (centers < hi), axis=3)
                                 for lo, hi in BOXES])


def probe(volume, x, y, z):
    return volume[tuple(np.floor(([x, y, z]-np.array(ORIGIN))/PITCH).astype(int))]


class FusionTests(unittest.TestCase):
    def test_narrow_rims_hollow_interior_and_occlusion(self):
        cameras = [(0, 0, 1.3), (.17, -1.08, .53), (-.1, 1.18, .44),
                   (1.07, .08, .49), (-1.08, -.3, .65)]
        frames = [render(eye) for eye in cameras]
        one = carve(frames[:1], ORIGIN, SHAPE, PITCH)
        many = carve(frames, ORIGIN, SHAPE, PITCH)
        self.assertEqual(many.shape, SHAPE)
        self.assertEqual(many.dtype, np.bool_)
        self.assertFalse(many[:, :, :2].any())  # ground and below
        self.assertTrue(probe(one, .18, 0., .065))  # table shadow
        self.assertFalse(probe(many, .18, 0., .065))
        self.assertFalse(probe(many, -.12, 0., .10))  # open cavity
        self.assertTrue(probe(many, -.12, 0., .012))  # base
        self.assertTrue(probe(many, -.27, 0., .10))  # thin side
        self.assertTrue(probe(many, .32, .176, .012))  # disconnected block
        expected = truth()

        def iou(grid):
            return (grid & expected).sum()/(grid | expected).sum()

        self.assertGreater(iou(many), iou(one)+.12)
        self.assertGreater(iou(many), .80)
        np.testing.assert_array_equal(many, carve(frames[::-1], ORIGIN, SHAPE, PITCH))

    def test_floor_background_unobserved_and_depth_tolerance(self):
        # A forward ray through x=y=0. The camera looks vertically down.
        T = np.diag([1., -1., -1., 1.])
        T[2, 3] = 1.
        K = np.array([[10., 0., .5], [0., 10., .5], [0., 0., 1.]])

        def view(d):
            return dict(rgb=np.zeros((1, 1, 3), np.uint8),
                        depth=np.array([[d]], np.float32), T=T, K=K)

        def line(*d):
            grid = carve([view(v) for v in d], (-.005, -.005, 0.), (1, 1, 35), .01)
            return grid[0, 0]

        # Return z=.193 m. The center at .195 falls inside the 2.5 mm slack.
        np.testing.assert_array_equal(line(.807), np.arange(35) < 20)
        np.testing.assert_array_equal(line(.807), line(0., np.nan, .807))
        self.assertFalse(line(.807, np.inf).any())
        self.assertFalse(line(1.).any())
        self.assertFalse(line(np.nan, 0.).any())
        self.assertFalse(carve([view(.8)], (1., 0., 0.), (2, 2, 2), .01).any())  # outside
        self.assertFalse(carve([view(.8)], (0., 0., 1.1), (2, 2, 2), .01).any())  # behind

    def test_invalid_inputs(self):
        frame = render((0, 0, 1.3))
        for frames in ([], [dict(frame, T=np.zeros((4, 4)))],
                       [dict(frame, K=np.eye(4))], [dict(frame, depth=frame["depth"][:-1])]):
            with self.assertRaises(ValueError):
                carve(frames, ORIGIN, SHAPE, PITCH)
        for shape, pitch in (((0, 1, 1), .01), ((2, 3, 4), 0.), ((1., 2., 3.), PITCH)):
            with self.assertRaises(ValueError):
                carve([frame], ORIGIN, shape, pitch)
