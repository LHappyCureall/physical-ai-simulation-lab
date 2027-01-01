import unittest
import numpy as np
from carry_lab import rebuild as r


class Occlusions(unittest.TestCase):
    def setUp(self):
        self.start = np.zeros((3,7))
        self.start[:,-1] = 1.
        self.cmd = [0.,0.,.06,0.,.4]
        self.track = r.Tracker(np.full((2,3,2),.5))

    def step(self,pose,t):
        return self.track.update(pose,self.start,self.cmd,self.start,t)

    def test_causal_outage_and_reacquisition(self):
        pose = self.start.copy()
        pose[1,0] = .018
        self.step(pose,16)
        pose[1] = np.nan
        x = self.step(pose,24)
        self.assertTrue(np.isnan(pose[1]).all())
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(self.track.guard(self.start,True,1.,1.)['shadow_brake'])
        self.assertFalse(self.track.guard(self.start,False,1.,1.)['shadow_brake'])
        np.testing.assert_allclose(self.step(self.start,32),self.start)
        self.assertEqual(self.track.guard(self.start,True,.3,1.)['rebuilt'],0)

    def test_sign_does_not_invent_a_turn(self):
        pose = self.start.copy()
        pose[0,3:] *= -1.
        self.step(pose,12)
        pose[0] = np.nan
        inferred = self.step(pose,20)
        self.assertAlmostEqual(abs(inferred[0,6]),1.)
        self.assertEqual(self.track.age[0],8)
        with self.assertRaises(ValueError):
            self.step(pose,16)

    def test_never_overwrite_history(self):
        self.step(np.full((3,7),np.nan),8)
        np.testing.assert_array_equal(self.track.last,self.start)
        np.testing.assert_array_equal(self.track.age,[8,8,8])
        before = self.track.state.copy()
        self.step(self.start,16)
        np.testing.assert_array_equal(before,self.start)
