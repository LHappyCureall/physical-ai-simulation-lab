"""V156. Match actual servo exposures and keep occlusions out of pose errors."""
import unittest

import numpy as np

from steady_lab import sensing,vision


class RandomizedSensingTests(unittest.TestCase):
    def setUp(self):
        x = np.zeros((3,7))
        x[:,0] = [.49,.51,.55]
        x[:,6] = 1.
        state = np.zeros((13,3,13))
        state[:,:,:7] = x
        state[6,0,0] += .003
        action = np.array([.36,.01,.43,.05,.39])
        pre = x.copy()
        pre[1,0] += .0043
        pre[2] = np.nan
        frames = np.stack([x,x,x])
        frames[0,1] = np.nan
        frames[1] = np.nan
        frames[2,0,5:] = np.sqrt(.5)
        self.trace = dict(state=state,goal=x[0,:2],ticks=np.array([0,3,8,12]),
                          actions=np.stack([action]*3),observed=np.stack([x]*4),
                          phase=np.array([1,2,3,1,2,2,2,3,1,2,2,3]),
                          pre_ticks=np.array([3]),pre_pose=pre[None],
                          servo_ticks=np.array([6,7,11]),servo_pose=frames)
        events = [[],[],[]]
        for i,k,t in [(0,1,2),(1,1,3),(2,2,2)]:
            if not events[k]:
                f = vision.Filter()
            f.update(frames[i],x,action,t)
            events[k].append(dict(tick=t,**f.report))
        self.log = dict(events=events)

    def test_actual_state_at_tick_and_stroke_reset(self):
        samples = sensing.replay(self.trace,self.log)
        results = sensing.pooled([samples])
        pre = results['pre']
        self.assertEqual((pre['visible'],pre['missing']),(2,1))
        self.assertEqual(pre['filtered']['over_2mm'],1)
        self.assertNotIn('uncertainty',pre)
        servo = results['servo']
        self.assertEqual((servo['frames'],servo['visible'],servo['missing']),(3,5,4))
        self.assertAlmostEqual(servo['raw']['mean_mm'],3./5)
        self.assertAlmostEqual(servo['raw']['mean_deg'],90./5)
        self.assertEqual(servo['filtered']['over_30deg'],1)
        u = servo['uncertainty']
        self.assertEqual((u['visible']['samples'],u['missing']['samples']),(5,4))
        self.assertGreater(u['missing']['mean_sigma_mm'],u['visible']['mean_sigma_mm'])
        self.assertNotIn('rms_error_mm',u['missing'])

    def test_distinguish_inherited_filter(self):
        from belief_lab import vision as inherited
        event = self.log['events'][1][0]
        f = inherited.Filter()
        f.update(self.trace['servo_pose'][0],self.trace['observed'][1],self.trace['actions'][1],2)
        self.assertNotEqual(event['vision_shift_mm'],f.report['vision_shift_mm'])
        event.update(f.report)
        with self.assertRaisesRegex(ValueError,'Mismatched vision diagnostic'):
            sensing.replay(self.trace,self.log)

    def test_no_estimate_is_not_zero_error(self):
        rows = sensing.replay(self.trace,self.log)['servo']
        for subset in (rows[1:2],rows[:0]):
            report = sensing.summary(subset,True)
            self.assertIsNone(report['raw'])
            self.assertIsNone(report['filtered'])
            self.assertIsNone(report['uncertainty']['visible'])
            self.assertEqual(report['missing'],3*len(subset))
        self.assertEqual(sensing.pooled([])['servo']['frames'],0)
        stopped = dict(self.trace,servo_ticks=np.array([]),servo_pose=np.array([]))
        self.assertEqual(sensing.replay(stopped,dict(events=[[],[],[]]))['servo'].shape,(0,3,5))

    def test_sensor_diagnostics_must_replay(self):
        e = self.log['events'][1][0]
        for key in ('tick','vision_sigma_mm','vision_missing','vision_shift_mm'):
            with self.subTest(field=key):
                original = e[key]
                e[key] += 1
                with self.assertRaises(ValueError):
                    sensing.replay(self.trace,self.log)
                e[key] = original
        del e['vision_sigma_mm']
        with self.assertRaises(ValueError):
            sensing.replay(self.trace,self.log)

    def test_exposures_are_one_to_one(self):
        z = self.trace
        with self.assertRaisesRegex(ValueError,'sample clock'):
            sensing.replay(dict(z,servo_ticks=np.array([6,6,11])),self.log)
        with self.assertRaisesRegex(ValueError,'current push'):
            sensing.replay(dict(z,servo_ticks=np.array([6,8,11])),self.log)
        with self.assertRaisesRegex(ValueError,'Missing feedback'):
            sensing.replay(dict(z,servo_ticks=z['servo_ticks'][:-1],
                                servo_pose=z['servo_pose'][:-1]),self.log)
        self.log['events'][-1].clear()
        with self.assertRaisesRegex(ValueError,'Extra feedback'):
            sensing.replay(z,self.log)

    def test_visibility_and_variance_integrity(self):
        x = self.trace['observed'][0]
        with self.assertRaisesRegex(ValueError,'visibility'):
            sensing.sample(x,self.trace['servo_pose'][0],x)
        with self.assertRaisesRegex(ValueError,'variance'):
            sensing.sample(x,x,x,-np.ones((3,2)))
