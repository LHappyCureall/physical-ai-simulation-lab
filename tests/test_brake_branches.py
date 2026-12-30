import unittest
import numpy as np
from brake_lab import branches as b


class Branches(unittest.TestCase):
    def test_trim_only_affects_longitudinal_motion(self):
        x = np.array([.4,0.,.46,.08,.4])
        for m in b.OFFSETS.values():
            a = b.variant(x,m)
            np.testing.assert_array_equal(a[[0,1,4]],x[[0,1,4]])
            np.testing.assert_allclose(a[2:4]-x[2:4],np.array([.6,.8])*m/1000.,atol=1.e-9)

    def test_exclude_reverse_or_extended_stroke(self):
        with self.assertRaises(ValueError):
            b.variant([.4,0.,.42,0.,.4],-20.)
        with self.assertRaises(ValueError):
            b.variant([.4,0.,.45,0.,.4],10.)

    def test_strict_boundaries(self):
        self.assertTrue(b.endpoint(np.array([.01,0]),np.zeros(2),20.)['success'])
        self.assertFalse(b.endpoint(np.array([.01,0]),np.zeros(2),20.001)['success'])
