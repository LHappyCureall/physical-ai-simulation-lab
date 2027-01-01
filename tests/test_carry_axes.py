import unittest
import numpy as np
from carry_lab import axes


class Compensation(unittest.TestCase):
    def test_robust_both_axes(self):
        for scale in (1.,.4):
            step,gain = axes.solve(np.array([12.,-10.]),np.zeros(2),np.zeros(2),np.eye(2),22,scale)
            self.assertGreater(step[0],0.)
            self.assertLess(step[1],0.)
            self.assertGreater(gain,0.)
            self.assertLessEqual(np.linalg.norm(step),scale*3.5)

    def test_brake_and_overshoot_have_priority(self):
        for base,prev,left in [([-1.,0.],[0.,0.],22),([0.,0.],[-1.,0.],22),
                               ([0.,0.],[0.,0.],45),([0.,0.],[0.,0.],5)]:
            step,gain = axes.solve(np.array([25.,-10.]),np.array(base),prev,np.eye(2),left,1.)
            np.testing.assert_array_equal(step,[0.,0.])
            self.assertEqual(gain,0.)
        step,_ = axes.solve(np.array([-4.,12.]),np.zeros(2),np.zeros(2),np.eye(2),26,1.)
        self.assertEqual(step[0],0.)

    def test_response_with_cross_coupling_refuses_bad_direction(self):
        step,_ = axes.solve(np.array([10.,0.]),np.zeros(2),np.zeros(2),
                            np.array([[-1.,.1],[1.,.2]]),24,1.)
        np.testing.assert_array_equal(step,[0.,0.])

    def test_mirror_equivariance(self):
        net = axes.load()
        x = np.ones(axes.joint.NF)*.4
        y = np.ones(axes.joint.NS)*.2
        def sample(d):
            return x,y*d,np.array([14.,3.*d]),np.array([15.,-1.*d]),.3
        right = axes.predict(net,sample(-1),24)
        np.testing.assert_allclose(right,axes.predict(net,sample(1),24)*[1.,-1.])
