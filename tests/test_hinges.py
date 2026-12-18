"""Position checks for the functional cabinet tasks, independent of Isaac Sim."""
import unittest

import numpy as np

from scene_lab.hinges import _anchor, _command, score


def _pose(kind, size, fraction):
    xyz = np.tile(_anchor(kind, size), (len(fraction), 1))
    angle = np.zeros(len(fraction))
    if kind == "door":
        angle = np.radians(-82.*fraction)
    else:
        xyz[:, 1] -= .72*size[1]*fraction
    return np.column_stack((xyz, np.zeros((len(fraction), 2)), np.sin(angle/2), np.cos(angle/2)))


class CabinetTests(unittest.TestCase):
    def setUp(self):
        self.cases = [("drawer", (.49, .27, .22)), ("door", (.42, .175, .48))]
        self.t = np.arange(361)/120
        self.open = np.array([_command(t) for t in self.t])

    def test_nominal_and_limited_stroke(self):
        for kind, size in self.cases:
            with self.subTest(kind=kind):
                samples = _pose(kind, size, self.open)
                samples[::3, 3:] *= -1  # Equivalent quaternion signs.
                record = score(kind, size, samples)
                self.assertTrue(record["passed"])
                self.assertEqual(record["stages"], 3)
                self.assertAlmostEqual(record["opening_fraction"], 1.)
                clipped = _pose(kind, size, np.minimum(.31, self.open))
                record = score(kind, size, clipped)
                self.assertTrue(record["balanced"])
                self.assertEqual(record["stages"], 0)

    def test_stage_prefix(self):
        for kind, size in self.cases:
            for missing, desired in (("hold", 1), ("return", 2)):
                fraction = self.open.copy()
                if missing == "hold":
                    fraction[(self.t > 1.5) & (self.t < 1.7)] = .55
                else:
                    fraction[self.t > 1.9] = 1.
                with self.subTest(kind=kind, missing=missing):
                    record = score(kind, size, _pose(kind, size, fraction))
                    self.assertEqual(record["stages"], desired)
                    self.assertFalse(record["passed"])

    def test_initial_balance_and_pivot(self):
        for kind, size in self.cases:
            initial = _pose(kind, size, self.open)
            initial[8, 1] -= .005
            self.assertFalse(score(kind, size, initial)["balanced"])
            displaced = _pose(kind, size, self.open)
            displaced[224, 0] += .010
            self.assertFalse(score(kind, size, displaced)["passed"])
            displaced[3, 6] = 0.
            with self.assertRaises(ValueError):
                score(kind, size, displaced)
