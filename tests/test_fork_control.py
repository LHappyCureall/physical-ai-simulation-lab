"""Falsifiable limits for the angular model, staging cost and promotion rule."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from fork_lab import promotion,rotation,search,robot
from reach_lab import contact


class TestForkControl(unittest.TestCase):
    def setUp(self):
        self.s,self.g,_ = robot.protocol('paired')[2]('west')[0]
        self.layout = robot.arm_layout('west')
        self.u = np.array([[.35,0.,.45,0.,.4],[.39,0.,.51,0.,.42]])
        self.path = np.repeat(self.s[None],2,axis=0)
        self.path[:,0,0] += [.04,.06]
        self.path[:,0,3:] = Rotation.from_euler('z',[3.13,-3.13]).as_quat()

    def test_angle_wrap_and_clamp(self):
        self.assertAlmostEqual(rotation.wrap(2*np.pi+.001),.001,places=12)
        w = np.zeros(27)
        w[0] = 1000.
        out,d = rotation.apply(w,self.s,self.u,self.path,.4,.2,.2)
        self.assertLessEqual(abs(d).max(),.24)
        self.assertLessEqual(abs(np.diff(np.r_[0.,d])).max(),.14+1.e-12)
        np.testing.assert_allclose(out[:,1:],self.path[:,1:])
        np.testing.assert_allclose(out[:,:,:3],self.path[:,:,:3])
        np.testing.assert_allclose(rotation.wrap(rotation.yaw(out[:,0])-rotation.yaw(self.path[:,0])),d,atol=1.e-9)
        self.assertTrue(np.allclose(np.linalg.norm(out[...,3:],axis=-1),1.))

    def test_prefix_causality(self):
        w = np.arange(27)*.0001
        a = rotation.apply(w,self.s,self.u,self.path,.41,.17,.22)
        b = rotation.apply(w,self.s,self.u[:1],self.path[:1],.41,.17,.22)
        np.testing.assert_allclose(a[0][0],b[0][0])
        with self.assertRaises(ValueError):
            rotation.apply(w,self.s,self.u[:1],self.path,.41,.17,.22)

    def test_shortlist_and_staging(self):
        for split in robot.FAMILIES:
            state,goal,_ = robot.protocol('paired')[2](split)[1]
            layout = robot.arm_layout(split)
            pose = state.copy()
            pose[0,:2] = goal-[.035,0.]
            geo = contact.frame(pose,layout)
            rays = search.finish_rays(pose,goal,layout,.5)
            self.assertTrue(contact.screen(geo,rays).all())
            for mode in ('full','nofork','norotation'):
                strategy = search.Strategy(pose,state,goal,layout,1,mode,.35)
                cache = dict(follow=None,moves=0,rotation=None,last_impulse=None)
                u,body = strategy.initial(geo,cache,1)
                self.assertLessEqual(len(u),36)
                self.assertEqual(len(u),len(body))
                self.assertEqual(strategy.reviews(1,1),4)
                self.assertFalse(strategy.fork)
            row = dict(path=[pose],predicted_hit_mass=0.)
            charge = search.staging(row,state,goal,layout,.5)
            self.assertEqual(row['future_rays'],len(rays))
            self.assertGreaterEqual(charge,0.)

    def test_promotion_conditions(self):
        a = dict(successes=6,breaches=1,executed=12,early=0,fifth=4,fifth_ms=112.,trials=12)
        b = dict(a,successes=8,fifth_ms=89.)
        self.assertEqual(promotion.decide(a,b,2,0)['active'],'full')
        self.assertEqual(promotion.decide(a,b,6,4)['active'],'v46')
        for change in (dict(early=1),dict(fifth=0,fifth_ms=None),dict(fifth_ms=100.),
                       dict(breaches=2),dict(executed=11)):
            self.assertEqual(promotion.decide(a,dict(b,**change),2,0)['active'],'v46')
        with self.assertRaises(ValueError):
            promotion.decide(a,b,1,0)
        with TemporaryDirectory() as tmp:
            self.assertEqual(promotion.active(Path(tmp)),'v46')
