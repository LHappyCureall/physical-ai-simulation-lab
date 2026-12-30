"""V149. The vision layer must preserve missing observations and stale checks."""
import unittest
import numpy as np

from belief_lab import vision
from belief_lab.vision_fit import twin_errors


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.start = np.zeros((3,7))
        self.start[:,0] = [.44,.55,.62]
        self.start[:,6] = 1.
        self.cmd = np.array([.34,.01,.46,.03,.42])

    def test_stale_and_hidden(self):
        pose = self.start.copy()
        pose[0,0] += .00401
        pose[1] = np.nan
        pose[2,0] += .00045
        original = pose.copy()
        fresh = vision.preflight(pose,self.start)
        np.testing.assert_array_equal(pose,original)
        np.testing.assert_array_equal(fresh[:2],original[:2])
        self.assertGreater(np.linalg.norm(fresh[0,:2]-self.start[0,:2]),.004)
        self.assertTrue(np.isnan(fresh[1]).all())
        self.assertLess(abs(fresh[2,0]-self.start[2,0]),.00045)

    def test_order_and_reappearance(self):
        tracker = vision.Filter()
        start = self.start
        tracker.update(start,start,self.cmd,32)
        first = tracker.report['vision_sigma_mm']
        missed = tracker.update(np.full_like(start,np.nan),start,self.cmd,40)
        self.assertTrue(np.isnan(missed).all())
        self.assertEqual(tracker.report['vision_missing'],3)
        self.assertGreater(tracker.report['vision_sigma_mm'],first)
        pose = self.start.copy()
        pose[0,1] += .023
        estimate = tracker.update(pose,start,self.cmd,56)
        self.assertLess(abs(estimate[0,1]-pose[0,1]),.000801)
        self.assertEqual(tracker.report['vision_missing'],0)
        for tick in (56,32,-1,float('nan'),56.5):
            with self.assertRaises(ValueError):
                tracker.update(pose,start,self.cmd,tick)

    def test_per_body_memory_and_caps(self):
        pose = self.start.copy()
        pose[1,1] = .001
        x,y = vision.Filter(),vision.Filter()
        x.update(pose,self.start,self.cmd,24)
        y.update(self.start,self.start,self.cmd,24)
        a = x.update(self.start,self.start,self.cmd,32)
        b = y.update(self.start,self.start,self.cmd,32)
        self.assertGreater(abs(a[1,1]-b[1,1]),1.e-6)
        np.testing.assert_array_equal(a[[0,2]],b[[0,2]])
        self.assertLessEqual(np.abs(a[:,:2]-self.start[:,:2]).max(),.000801)

    def test_quaternion_hemisphere(self):
        pose = self.start.copy()
        pose[0,6] = -1.
        pose[1,5:] = np.sqrt(.5)
        fresh = vision.Filter().update(pose,self.start,self.cmd,48)
        np.testing.assert_allclose(np.linalg.norm(fresh[:,3:],axis=1),1.)
        self.assertAlmostEqual(abs(fresh[0,6]),1.)
        np.testing.assert_allclose(fresh[1,3:],pose[1,3:])

    def test_twin_noise_requires_identical_state_and_tick(self):
        a = dict(state=np.zeros((4,3,13)),pre_ticks=np.array([],dtype=int),
                 servo_ticks=np.array([1,2,3]),servo_pose=np.zeros((3,3,7)))
        b = {k:v.copy() for k,v in a.items()}
        b['servo_pose'][0,1,0] = .0001
        b['servo_pose'][0,2,0] = np.nan
        b['servo_ticks'][1] = 0
        b['state'][3,1,8] = 1.e-8
        samples = list(twin_errors(a,b))
        self.assertEqual(len(samples),1)
        np.testing.assert_array_equal(samples[0],[[0.,0.],[-.1,0.]])

    def test_model_is_immutable(self):
        with self.assertRaises(ValueError):
            vision.load()['bias'][0,0] = 99.
