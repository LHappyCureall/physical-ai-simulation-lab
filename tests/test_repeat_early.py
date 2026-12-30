"""V147 latency margin, runout and preserved inherited controls."""
import unittest
import numpy as np

from brake_lab import stop
from repeat_lab import early, early_fit


class Base:
    hz = 30.

    def feedback(self,*args):
        return np.array([0.,.001])

    def schedule(self,cmd):
        return range(48,130,8)


class Early(unittest.TestCase):
    def setUp(self):
        self.reset = np.zeros((3,7))
        self.pose = self.reset.copy()
        self.cmd = np.array([.32,0.,.47,0.,.45])
        self.plan = dict(horizon=dict(body=1),estimated_friction=.3)

    def make(self,enabled=True):
        c = early.Controller(stop.Controller(Base(),np.zeros(10)),self.plan,early_enabled=enabled)
        c.weights = np.eye(1,early.N)[0]*10.
        return c

    def step(self,c,tick,d):
        self.pose[1,1] = .001*d
        return c.feedback(self.pose,self.reset,self.reset,np.zeros(2),self.cmd,self.reset,tick,np.zeros(2))

    def test_no_inherited_alarm_and_hold(self):
        c = self.make()
        np.testing.assert_array_equal(self.step(c,48,4.),[0.,.001])
        early_request = self.step(c,56,8.)
        np.testing.assert_allclose(early_request,[-.00365,.001])
        e = c.events[-1]
        self.assertFalse(e['base_alarm'])
        self.assertTrue(e['early_alarm'])
        self.assertAlmostEqual(e['early_peak_mm'],22.)
        self.assertAlmostEqual(e['trim_mm'],3.65)
        np.testing.assert_allclose(self.step(c,112,np.nan),early_request)
        self.assertTrue(c.events[-1]['latched'])
        self.assertFalse(c.events[-1]['early_alarm'])

    def test_ablation_is_observational(self):
        c = self.make(False)
        self.step(c,48,4.)
        np.testing.assert_array_equal(self.step(c,56,8.),[0.,.001])
        self.assertTrue(c.events[-1]['early_alarm'])
        self.assertFalse(c.events[-1]['latched'])

    def test_inherited_emergency_dominates(self):
        c = self.make()
        self.step(c,48,4.)
        self.step(c,56,8.)
        after = self.step(c,64,19.)
        self.assertTrue(c.events[-1]['base_latched'])
        self.assertEqual(c.events[-1]['early_trim_mm'],0.)
        self.assertLess(after[0],-.005)
        self.assertLessEqual(np.linalg.norm(after),.01000001)

    def test_speed_from_same_body_required(self):
        x = np.zeros((2,10))
        x[0,1],x[1,2] = 19.,4.
        z = early.features(x,self.cmd,48,.3)
        def alarm(tick):
            return early.warning(x,z,np.zeros(early.N),self.cmd,tick)[0]
        self.assertFalse(alarm(48))
        x[0,2] = .8
        self.assertTrue(alarm(48))
        self.assertFalse(alarm(103))

    def test_training_target_is_growth_after_request(self):
        states = np.zeros((135,3,13))
        states[48,1,0] = .005
        states[113,1,0] = .017
        frames = [(48,self.pose.copy(),np.zeros(2),np.array([-.001,0.]))]
        def sample():
            return next(early_fit.samples(self.cmd,self.plan,frames,self.reset,self.reset,None,states,0))
        _,_,trace = sample()
        z,y,speed = early_fit.decelerating([(self.cmd,None,trace)])
        np.testing.assert_allclose(y,[12.,0.])
        states[113,1,0] = .024
        _,crossing,altered = sample()
        self.assertEqual(crossing,113)
        np.testing.assert_allclose(z,altered[0][2])
        self.assertFalse(early.load().flags.writeable)
