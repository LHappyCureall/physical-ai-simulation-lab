"""The V151 correction must never undo braking or use future information."""
import unittest

import numpy as np

from belief_lab import joint,joint_fit
from repeat_lab import lateral_data


class Base:
    hz = 30.

    def __init__(self):
        self.events = []
        self.request = np.zeros(2)
        self.row = dict(alarm=False,latched=False,trim_mm=0.,visible=2,drift_mm=1.,
                        forecast_mm=1.5,early_peak_mm=2.)

    def feedback(self,*args):
        self.events.append(dict(self.row,tick=args[-2]))
        return self.request

    def schedule(self,cmd):
        return range(48,140,8)


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.start = np.zeros((3,7))
        self.start[:,0] = [.42,.5,.6]
        self.start[:,6] = 1.
        self.pose = self.start.copy()
        self.goal = np.array([.465,.012])
        self.cmd = np.array([.36,0.,.48,0.,.45])
        self.guide = self.start.copy()
        self.guide[0,:2] = self.goal
        self.p = dict(horizon=dict(body=0),estimated_friction=.34,estimated_mass=.24,
                      predicted=[self.guide])

    def make(self,enabled=True):
        s = joint.Controller(Base(),self.p,enabled=enabled)
        s.coef = np.r_[np.zeros(joint.NF+joint.NS),[1.,.05,-.02,.2]]
        return s

    def step(self,s,tick,px):
        self.pose[0,0] = px
        return s.feedback(self.pose,self.start,self.start,self.goal,self.cmd,self.guide,tick,np.zeros(2))

    def test_joint_and_ablated(self):
        for enabled in (False,True):
            s = self.make(enabled)
            self.assertTrue(s.include_lift)
            self.assertEqual(s.schedule(self.cmd),s.base.schedule(self.cmd))
            self.assertEqual(s.hz,s.base.hz)
            np.testing.assert_array_equal(self.step(s,72,.430),np.zeros(2))
            corrected = self.step(s,80,.438)
            self.assertEqual(s.events[-1]['joint_active'],enabled)
            self.assertAlmostEqual(s.events[-1]['predicted_gap_mm'],27.)
            self.assertAlmostEqual(s.events[-1]['predicted_side_mm'],12.)
            if enabled:
                self.assertTrue(np.all(corrected>0))
                self.assertGreater(s.events[-1]['joint_gain_mm'],0.)
            else:
                np.testing.assert_array_equal(corrected,np.zeros(2))
            self.assertNotIn('joint_active',s.base.events[-1])

    def test_protect_each_guard(self):
        for changes in [dict(alarm=True),dict(latched=True),dict(trim_mm=1.),
                        dict(visible=1),dict(drift_mm=12.),dict(forecast_mm=16.),
                        dict(early_peak_mm=15.)]:
            s = self.make()
            self.step(s,72,.430)
            s.base.row.update(changes)
            np.testing.assert_array_equal(self.step(s,80,.438),s.base.request)
            self.assertFalse(s.events[-1]['joint_active'])
        s = self.make()
        s.base.request = np.array([-.004,.001])
        np.testing.assert_array_equal(self.step(s,72,.430),s.base.request)
        s.base.request = np.zeros(2)
        # Do not reapply positive thrust after an inherited negative request.
        np.testing.assert_array_equal(self.step(s,80,.438),s.base.request)

    def test_skip_after_clock_and_visibility_failures(self):
        s = self.make()
        self.step(s,48,.428)
        for tick,px in ((88,.440),(96,np.nan),(104,.450),(112,.455)):
            np.testing.assert_array_equal(self.step(s,tick,px),s.base.request)
            self.assertIsNone(s.events[-1]['predicted_gap_mm'])
        self.p['horizon']['body'] = 1
        s = self.make()
        self.step(s,72,.430)
        np.testing.assert_array_equal(self.step(s,80,.438),s.base.request)

    def test_constraints_in_every_direction(self):
        response = joint.load()[-4:].reshape(2,2)
        self.assertFalse(joint.load().flags.writeable)
        for angle in np.linspace(0.,2.*np.pi,17):
            axes = np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
            for goal in ([25.,8.],[10.,-15.],[2.,-2.],[-15.,-6.]):
                for old in ([1.,3.],[4.,-5.],[0.,9.],[-1.,0.]):
                    request = .001*(old@axes)
                    change,gain = joint.optimize(np.array(goal),request,request,axes,response,30)
                    self.assertLessEqual(np.linalg.norm(request+.001*(change@axes)),.01000001)
                    self.assertLessEqual(abs(change[1]),1.5)
                    self.assertTrue(0.<=change[0]<=4.)
                    if goal[0]<4. or old[0]<0.:
                        self.assertEqual(change[0],0.)
                    if np.any(change):
                        self.assertGreater(gain,.05)

    def test_future_state_only_changes_label(self):
        first = self.start.copy()
        first[0,0] = .430
        self.pose[0,0] = .438
        states = np.zeros((2,3,13))
        frames = [(k,x,np.zeros(2),np.zeros(2)) for k,x in [(72,first),(80,self.pose)]]
        def sample():
            return next(joint_fit.samples(self.cmd,self.p,frames,self.start,self.start,self.goal,states,0))
        a = sample()
        states[-1,0,:2] = [.013,-.004]
        b = sample()
        for x,y in zip(a[0],b[0]):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_allclose(b[1]-a[1],[13.,-4.])

    def test_branch_roles(self):
        coeff,counts = joint_fit.response({})
        self.assertEqual(counts['brake']['fit'],16)
        self.assertEqual(counts['pivot']['fit'],20)
        np.testing.assert_array_equal(coeff.ravel(),joint.load()[-4:])
        report = lateral_data.read(joint.ROOT/'fit.json')
        self.assertEqual(report['holdout']['samples'],596)
        self.assertEqual(report['weights'],lateral_data.digest(joint.WEIGHTS))
