"""Independent tile-SAT checks for the optional framewise repair."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from constrained_lab.overlap import measure
from constrained_lab.separate import CLEARANCE, repair
from pose_lab.geometry import CELL


def bodies(n, steps=1):
    x = np.zeros((1, steps, n, 7))
    x[..., 2] = .13
    x[..., 6] = 1.
    return x, [np.zeros((1, 2)) for _ in range(n)]


class SeparationTests(unittest.TestCase):
    def test_inverse_mass_pair_and_no_input_mutation(self):
        x, layout = bodies(2)
        x[..., 1, 0] = .018
        original = x.copy()
        mass = np.array([[.1, .3]])
        y = repair(x, layout, mass)
        gap = CELL+CLEARANCE-.018
        np.testing.assert_allclose(y[0, 0, :, 0]-x[0, 0, :, 0], [-.75*gap, .25*gap])
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(x[..., 1:], y[..., 1:])
        self.assertEqual(measure(y, layout, stride=1)['peak_mm'], 0.)

    def test_wall_limits_the_lighter_object(self):
        x, layout = bodies(2)
        x[0, 0, :, 0] = [.38-CELL/2, .35]
        y = repair(x, layout, [[.12, .28]])
        self.assertAlmostEqual(y[0, 0, 0, 0], x[0, 0, 0, 0])
        self.assertAlmostEqual(y[0, 0, 1, 0], x[0, 0, 0, 0]-CELL-CLEARANCE)
        self.assertLessEqual(np.abs(y[..., :2]).max()+CELL/2, .38)

    def test_no_repair_of_stacked_or_interlocking_pieces(self):
        x, layout = bodies(2, steps=2)
        layout[0] = np.array([[-.045, 0.], [.045, 0.]])
        x[0, 1, 1, :3] = [.045, 0., .21]
        np.testing.assert_array_equal(repair(x, layout, [[.23, .19]]), x)

    def test_tile_interval_union(self):
        # A short exit from the first column alone leads into a second column.
        x, layout = bodies(2)
        layout[0] = np.array([[i*CELL, j*CELL] for i in range(2) for j in (-1, 0, 1)])
        x[0, 0, 1, 0] = .009
        y = repair(x, layout, [[.2, .2]])
        self.assertEqual(measure(y, layout, stride=1)['peak_mm'], 0.)
        self.assertAlmostEqual(y[0, 0, 1, 0]-y[0, 0, 0, 0], -CELL-CLEARANCE)

    def test_multiple_contacts_and_frame_independence(self):
        x, layout = bodies(6, steps=4)
        rng = np.random.default_rng(190)
        x[0, 1:, :, :2] = rng.normal(scale=.014, size=(3, 6, 2))
        x[0, 1:, :, 3:] = Rotation.random(18, random_state=rng).as_quat().reshape(3, 6, 4)
        mass = np.linspace(.14, .28, 6)[None]
        y = repair(x, layout, mass)
        before, after = (measure(a, layout, stride=1)['overlapping_pairs'] for a in (x, y))
        self.assertLess(after, before/3)
        np.testing.assert_array_equal(y[..., 2:], x[..., 2:])
        np.testing.assert_allclose(repair(x[:, ::-1], layout, mass)[:, ::-1], y, atol=1.e-12)

    def test_reject_invalid_mass(self):
        x, layout = bodies(2)
        for mass in ([[.1, 0.]], [[np.nan, .2]], [[.1]]):
            with self.assertRaises(ValueError):
                repair(x, layout, mass)


if __name__ == '__main__':
    unittest.main()
