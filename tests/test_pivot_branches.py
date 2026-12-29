import unittest

import numpy as np
from pivot_lab.branches import variant, endpoint


class PhysicalIntervention(unittest.TestCase):
    def test_signed_offset_is_local_to_command(self):
        for theta in np.linspace(0., 2*np.pi, 13):
            u = np.array([np.cos(theta),np.sin(theta)])
            c = np.r_[.4,.05,np.array([.4,.05])+.08*u,.48]
            original = c.copy()
            for mm in (-4.,0.,4.):
                d = variant(c,mm)-c
                np.testing.assert_array_equal(d[[0,1,4]],np.zeros(3))
                self.assertAlmostEqual(d[2:4]@u,0.)
                self.assertAlmostEqual(1000.*d[2:4]@np.array([-u[1],u[0]]),mm)
            np.testing.assert_array_equal(c,original)

    def test_reject_zero_motion_and_out_of_panel(self):
        self.assertRaises(ValueError,variant,[0.,0.,0.,0.,1.],0.)
        self.assertRaises(ValueError,variant,[0.,0.,1.,0.,1.],4.01)

    def test_prior_breach_cannot_be_undone(self):
        goal = np.zeros(2)
        self.assertTrue(endpoint(np.array([.01,0.]),goal,20.)['success'])
        self.assertFalse(endpoint(goal,goal,20.001)['success'])
        self.assertFalse(endpoint(np.array([.01001,0.]),goal,0.)['success'])
