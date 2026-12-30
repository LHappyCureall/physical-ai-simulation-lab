"""Tests of the causal in-stroke monitor and the bounded longitudinal intervention."""
import unittest
import numpy as np

from brake_lab import stop


class Base:
    hz = 30.
    def feedback(self,*args):
        return np.array([.001,.002])

    def schedule(self,cmd):
        return range(8,125,8)


class Motion(unittest.TestCase):
    def setUp(self):
        self.origin = np.zeros((3,7))
        self.pose = self.origin.copy()
        self.cmd = np.array([.3,0.,.44,0.,.45])

    def step(self,c,tick,mm):
        self.pose[1,0] = mm*.001
        return c.feedback(self.pose,self.origin,self.origin,None,self.cmd,None,tick,np.zeros(2))

    def test_latched_during_dropout_and_lift(self):
        c = stop.Controller(Base(),np.zeros(10))
        np.testing.assert_array_equal(self.step(c,48,5),[.001,.002])
        x = self.step(c,56,14)
        self.assertLess(x[0],-.007)
        self.assertAlmostEqual(x[1],.002)
        self.assertLessEqual(np.linalg.norm(x),.01000001)
        self.assertTrue(c.events[-1]['alarm'])
        self.assertEqual(c.hz,30.)
        for tick in (64,96,112):
            np.testing.assert_allclose(self.step(c,tick,np.nan),x)
            self.assertTrue(c.events[-1]['latched'])
            self.assertEqual(c.events[-1]['visible'],1)

    def test_mute_preserves_detector(self):
        c = stop.Controller(Base(),np.zeros(10),False)
        self.step(c,48,6)
        np.testing.assert_array_equal(self.step(c,56,15),[.001,.002])
        self.assertTrue(c.events[-1]['alarm'])
        self.assertFalse(c.events[-1]['latched'])
        self.assertEqual(c.events[-1]['trim_mm'],0.)

    def test_no_alarm_after_release(self):
        c = stop.Controller(Base(),stop.load())
        self.step(c,112,26)
        self.assertFalse(c.events[-1]['alarm'])

    def test_never_difference_occluded_opposite_neighbor(self):
        ob = stop.Observer()
        self.pose[1,0] = .012
        self.pose[2,:] = np.nan
        ob.update(self.pose,self.origin,self.origin,self.cmd,40)
        self.pose[1,:] = np.nan
        self.pose[2,:] = 0.
        x,_ = ob.update(self.pose,self.origin,self.origin,self.cmd,48)
        self.assertEqual(x[0,2],0.)
        self.assertEqual(x[1,2],0.)
        self.assertAlmostEqual(x[0,1],12.)

    def test_causality(self):
        c = stop.Controller(Base(),np.zeros(10))
        self.step(c,48,6)
        with self.assertRaises(ValueError):
            self.step(c,48,16)

    def test_actuator(self):
        vals = [stop.choose(p,0.) for p in range(41)]
        self.assertEqual(vals,sorted(vals))
        self.assertEqual(vals[0],0.)
        self.assertEqual(vals[-1],10.)
