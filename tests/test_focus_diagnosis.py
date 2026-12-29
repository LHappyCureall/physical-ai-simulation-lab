import unittest

import numpy as np

from focus_lab.diagnosis import displacement, outcome, timing


class FocusDiagnosis(unittest.TestCase):
    def test_axis_and_continuous_limits(self):
        def check(x, y, drift=0):
            d = float(np.hypot(x, y))
            return outcome(dict(longitudinal_mm=x,transverse_mm=y,final_mm=d,peak_mm=drift,
                                success=d<=10 and drift<=20))
        self.assertEqual(check(6.,8.,20.), 'pass')
        self.assertEqual(check(-11.,9.), 'short')
        self.assertEqual(check(11.,9.), 'long')
        self.assertEqual(check(-5.,-10.), 'lateral')
        self.assertEqual(check(0.,0.,20.0001), 'drift')

    def test_ragged_bootstrap_resamples_pairs(self):
        rows = [dict(calls=[[3,7],[2,6]]),dict(calls=[[1,2,3,90],[0,1,2,89]])]
        draws = np.array([[0,0],[1,1],[1,0]])
        for j in (False, True):
            result = timing(rows,draws,j)
            np.testing.assert_allclose(result['delta_ci95_ms'],[-1.,-1.])
            self.assertAlmostEqual(result['v128'],np.percentile([7,2] if j else [3,7,1,2,3,90],95))
        rows[1]['calls'][1] = [5.]
        self.assertRaises(ValueError,timing,rows,draws,True)

    def test_comparison_excludes_duration(self):
        self.assertEqual(displacement([0,0,0,0,1.],[0,0,.003,.004,2.]),5.)
