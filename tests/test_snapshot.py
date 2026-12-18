"""Verify baked USD primitive shapes without running the simulator."""

import unittest

import numpy as np

from asset_lab.snapshot import _box, _round, _srgb


class SnapshotTests(unittest.TestCase):
    def test_extent_and_winding(self):
        expected = np.array([.4, .4, 1.])
        examples = [(_box(1.), [1.]*3), (_round(.25), [.5]*3)]
        for i, axis in enumerate("ZXY"):
            examples.append((_round(.2, 1., axis), np.roll(expected, i)))
        for (xyz, indices), dimensions in examples:
            with self.subTest(dimensions=dimensions):
                np.testing.assert_allclose(np.ptp(xyz, axis=0), dimensions)
                a, b, c = xyz[indices].transpose(1, 0, 2)
                normals = np.cross(b-a, c-a)
                self.assertTrue((np.sum(normals*a, axis=1) > 0).all())

    def test_linear_to_srgb(self):
        np.testing.assert_allclose(_srgb([0., .18, 1.]), [0., .46136, 1.])
        np.testing.assert_allclose(_srgb([-.1, .001, 1.2]), [0., .01292, 1.])
