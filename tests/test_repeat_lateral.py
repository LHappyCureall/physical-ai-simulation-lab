"""The V146 servo uses observed poses and changes only the cross-track request."""
import unittest
import numpy as np

from brake_lab import stop
from repeat_lab import lateral, lateral_fit


class Base:
    hz = 30.

    def feedback(self,*args):
        return np.array([-.001,0.])

    def schedule(self,cmd):
        return range(48,130,8)


class Lateral(unittest.TestCase):
    def setUp(self):
        self.reset = np.zeros((3,7))
        self.reset[:,0] = [.4,.5,.6]
        self.pose = self.reset.copy()
        self.cmd = np.array([.32,0.,.47,0.,.45])
        self.goal = np.array([.449,.018])
        self.p = dict(horizon=dict(body=0),estimated_friction=.31,predicted=[self.reset])

    def make(self,enabled=True):
        c = lateral.Controller(stop.Controller(Base(),np.zeros(10)),self.p,enabled)
        c.weights = np.zeros(lateral.N)
        c.slope = .3
        return c

    def step(self,c,tick,x):
        self.pose[0,0] = x
        return c.feedback(self.pose,self.reset,self.reset,self.goal,self.cmd,self.reset,tick,np.zeros(2))

    def test_cross_track_and_disabled(self):
        for enabled in (True,False):
            c = self.make(enabled)
            np.testing.assert_array_equal(self.step(c,48,.403),[-.001,0.])
            after = self.step(c,56,.412)
            np.testing.assert_allclose(after,[-.001,.0016 if enabled else 0.])
            self.assertAlmostEqual(c.events[-1]['cross_error_mm'],18.)
            self.assertAlmostEqual(c.events[-1]['lateral_mm'],1.6 if enabled else 0.)
            self.assertEqual(c.schedule(self.cmd),range(48,130,8))

    def test_occlusion_and_lift(self):
        c = self.make()
        self.step(c,48,.403)
        self.pose[1] = np.nan
        np.testing.assert_array_equal(self.step(c,56,.412),[-.001,0.])
        self.pose[1] = self.reset[1]
        for t,x in ((64,np.nan),(96,.422),(112,.429)):
            np.testing.assert_array_equal(self.step(c,t,x),[-.001,0.])
            self.assertIsNone(c.events[-1]['cross_error_mm'])

    def test_no_intervention_on_neighbor_or_after_braking(self):
        self.p['horizon']['body'] = 1
        c = self.make()
        self.step(c,48,.403)
        np.testing.assert_array_equal(self.step(c,56,.412),[-.001,0.])
        self.p['horizon']['body'] = 0
        c = self.make()
        self.step(c,48,.403)
        self.pose[1,1] = .015
        after = self.step(c,56,.412)
        self.assertTrue(c.events[-1]['latched'])
        self.assertEqual(after[1],0.)

    def test_regularization_caps_and_symmetry(self):
        u,v = np.eye(2)
        for theta in np.linspace(-np.pi,np.pi,19):
            direction = np.array([np.cos(theta),np.sin(theta)])
            normal = np.array([-direction[1],direction[0]])
            for sign in (-1.,1.):
                old = direction*(-.0098)+normal*.001
                update = lateral.steer(old,direction,normal,sign*10.,.22)
                self.assertLessEqual(np.linalg.norm(update),.010000001)
                self.assertAlmostEqual(direction@update,-.0098)
                self.assertGreater((update-old)@normal*sign,0.)
        old = np.array([.001,.001])
        for error,slope in ((-6.,.3),(30.,.079),(30.,-.3)):
            np.testing.assert_array_equal(lateral.steer(old,u,v,error,slope),old)

    def test_only_labels_depend_on_physics(self):
        states = np.zeros((2,3,13))
        frames = [(48,self.pose.copy(),np.zeros(2),np.zeros(2))]
        self.pose[0,0] += .006
        frames.append((56,self.pose.copy(),np.zeros(2),np.zeros(2)))
        def sample():
            return next(lateral_fit.samples(self.cmd,self.p,frames,self.reset,self.reset,self.goal,states,0))
        a = sample()
        states[-1,0,1] += .010
        b = sample()
        np.testing.assert_array_equal(a[0],b[0])
        self.assertAlmostEqual(b[1]-a[1],10.)
        self.assertFalse(lateral.load().flags.writeable)
