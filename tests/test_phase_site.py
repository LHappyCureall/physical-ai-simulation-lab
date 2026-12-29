"""Check time alignment and full-rate extrema in the V140 web export."""
import unittest

import numpy as np

from tools.phase_site import trajectory


class ContactTimeline(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((25,3,2))
        self.state[:,0,0] = np.arange(25)*.5
        self.state[13,1,1] = 23.
        self.phase = np.repeat([0,1,2,3,4,5],[3,3,6,4,5,3])
        self.stats = dict(centers_mm=self.state[[8,10,12,16,24]].tolist(),
                          phase_event='lift',phase_actual=dict(approach=0.,push=0.,lift=23.,settle=0.))
        self.review = dict(phase=dict(approach_mm=0.,push_mm=4.,lift_mm=12.,settle_mm=7.,
                                    peak_mm=12.,breach=.07,breach_raw=.2,spread_mm=1.,
                                    xy_mm=self.stats['centers_mm']),risk_m=.002,rl_m=-.004,
                           rl=dict(prob=.1),reverse_prob=.14,visual_gain=.71)

    def extract(self):
        return trajectory(self.state,self.phase,[0,24],0,self.stats,self.review)

    def test_timing(self):
        t = self.extract()
        self.assertEqual(t['cuts'],[0,6,12,16,24])
        self.assertEqual(t['samples'],[8,10,12,16,24])
        self.assertIn([13,23.],t['curve'])
        self.assertEqual((t['risk'],t['rl']),(2.,-4.))

    def test_wrong_peak(self):
        self.review['phase']['peak_mm'] = 1.
        with self.assertRaises(ValueError):
            self.extract()

    def test_wrong_position(self):
        self.state[10,0,1] = 2.
        with self.assertRaises(AssertionError):
            self.extract()
