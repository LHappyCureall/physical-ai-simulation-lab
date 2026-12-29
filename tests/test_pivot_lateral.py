import unittest

import numpy as np

from pivot_lab.lateral_control import Adaptive, response


class Zero:
    hz = 15.

    def feedback(self,*args):
        return np.zeros(2)


class Steering(unittest.TestCase):
    def test_centered_sensitivity(self):
        self.assertAlmostEqual(response([.2,.003],[.2,-.003],[.1,0.,.2,0.,.4]),.75)
        self.assertAlmostEqual(response([.003,0.],[-.003,0.],[.1,0.,.1,.2,.4]),-.75)

    def command(self,gain=.45,drift=0.,tick=64,hidden=False):
        controller = Adaptive(Zero(),np.array([gain,0.,0.,0.,0.]))
        start = np.zeros((3,7))
        start[:,6] = 1.
        start[1:,1] = [.08,-.08]
        cmd = np.array([-.05,0.,.05,0.,.4])
        def read(t,x,missing):
            p = start.copy()
            p[0,0] = x
            p[1,0] = drift
            if missing:
                p[2] = np.nan
            return controller.feedback(p,start,start,np.array([.04,.013]),cmd,start,t,np.zeros(2))
        np.testing.assert_array_equal(read(tick-16,.015,False),np.zeros(2))
        return read(tick,.019,hidden)

    def test_lateral_only_with_two_measurements(self):
        np.testing.assert_allclose(self.command(),[0.,.00125])

    def test_no_correction_on_lift_or_near_limit(self):
        for x in (dict(tick=96),dict(gain=-.5),dict(drift=.015),dict(hidden=True)):
            np.testing.assert_array_equal(self.command(**x),np.zeros(2))
