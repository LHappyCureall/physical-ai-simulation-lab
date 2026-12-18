"""Controlled short pulls with known planar geometry."""
import json
import unittest
import numpy as np

from scene_lab.motion_fit import fit


def rotate(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


class MotionFitTests(unittest.TestCase):
    def setUp(self):
        self.center = np.array([.36, -.19])
        self.width = .39
        self.yaw = -.31
        self.rest = self.center + np.array([
            [-.35 * self.width, -.012],
            [ .35 * self.width, -.012],
        ]) @ rotate(self.yaw).T
        self.time = np.linspace(0., 1., 5)**2
        self.axis = np.array([.28, -.96])
        self.slide = self.rest + (.068 * self.time[:, None, None]) * self.axis

    def hinge(self, angle, radius):
        # Vary the offset in both axes, independent of the slab width.
        pivot = self.center + rotate(self.yaw) @ radius
        poses = [pivot + (self.rest - pivot) @ rotate(t * angle).T for t in self.time]
        return pivot, np.array(poses)

    def test_slide_sign_and_rest_geometry(self):
        for sign in (1, -1):
            est = fit(self.rest + sign * (self.slide - self.rest))
            self.assertEqual(est["kind"], "slide")
            np.testing.assert_allclose(est["axis"], sign * self.axis, atol=1e-12)
            self.assertIsNone(est["pivot"])
            self.assertEqual(est["turn"], 0)
            np.testing.assert_allclose(est["center"], self.center)
            self.assertAlmostEqual(est["width"], self.width)
            self.assertAlmostEqual(est["yaw"], self.yaw)
            json.dumps(est, allow_nan=False)

    def test_free_pivot_and_turn(self):
        for angle, radius in ((.35, [.155, -.018]), (-.22, [-.172, .005])):
            pivot, track = self.hinge(angle, radius)
            for observations in (track, track[[0, -1]]):
                est = fit(observations)
                self.assertEqual(est["kind"], "hinge")
                self.assertEqual(est["turn"], int(np.sign(angle)))
                self.assertIsNone(est["axis"])
                np.testing.assert_allclose(est["pivot"], pivot, atol=1e-12)
                json.dumps(est, allow_nan=False)

    def test_partial_visibility_noise_and_outlier(self):
        rng = np.random.default_rng(2901)
        pivot, track = self.hinge(-.38, [-.15, -.01])
        track += rng.normal(0., .0007, track.shape)
        track[1, 0] = np.nan
        track[2, 1] += [.032, -.027]
        est = fit(track)
        self.assertEqual(est["kind"], "hinge")
        np.testing.assert_allclose(est["pivot"], pivot, atol=.010)
        noisy = self.slide + rng.normal(0., .0007, self.slide.shape)
        noisy[2] = np.nan
        np.testing.assert_allclose(fit(noisy)["axis"], self.axis, atol=.025)

    def test_no_guess_on_unobserved_or_static_input(self):
        for points in (self.slide[:1], self.slide[:2], np.tile(self.rest, (5, 1, 1))):
            est = fit(points)
            self.assertEqual(est["kind"], "unknown")
            np.testing.assert_allclose(est["center"], self.center)
            self.assertAlmostEqual(est["width"], self.width)
            self.assertAlmostEqual(est["yaw"], self.yaw)
        bad = self.slide.copy()
        bad[0, 1, 0] = np.nan
        for points in (bad, self.slide[:0], np.zeros_like(self.slide)):
            est = fit(points)
            self.assertEqual(est["kind"], "unknown")
            self.assertIsNone(est["center"])
            json.dumps(est, allow_nan=False)
        with self.assertRaises(ValueError):
            fit(np.zeros((3, 3)))

    def test_nonrigid_or_ambiguous_motion(self):
        stretch = self.slide.copy()
        stretch[:, 1, 0] += np.linspace(0., .15, len(stretch))
        self.assertEqual(fit(stretch)["kind"], "unknown")
        _, small = self.hinge(.05, [.17, 0.])
        self.assertEqual(fit(small[[0, -1]])["kind"], "unknown")

    def test_marker_reversal_is_not_a_half_turn(self):
        static = np.tile(self.rest, (5, 1, 1))
        static[-1] = self.rest[::-1]
        self.assertEqual(fit(static)["kind"], "unknown")
        slide = self.slide.copy()
        slide[1] = self.slide[1, ::-1]
        self.assertEqual(fit(slide)["kind"], "slide")


if __name__ == "__main__":
    unittest.main()
