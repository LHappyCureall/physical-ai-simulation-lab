import unittest
import numpy as np
from pulse_lab import clock,clock_pair,clock_fit


class Timing(unittest.TestCase):
    def setUp(self):
        self.nominal = set(range(48,145,16))
        self.extra = set(range(56,137,16))
        self.cmd = np.array([.4,0.,.51,.02,.47])
        self.p = dict(horizon=dict(body=0),estimated_mass=.2,estimated_friction=.3)
        x = clock.features(self.cmd,self.p)[None,:]
        self.model = dict(x=x,activity=np.eye(180)[[40]],neighbors=1)

    def allocate(self):
        return clock.allocate(self.nominal,self.extra,self.cmd,self.p,model=self.model)

    def test_frame_after_contact(self):
        result = self.allocate()
        self.assertEqual(len(result),len(self.extra))
        self.assertIn(40,result)
        self.assertFalse(result & self.nominal)
        self.assertGreaterEqual(min(np.diff(sorted(self.nominal|result))),4)

    def test_causal(self):
        self.assertEqual(clock.VALUE[39,40],0.)
        self.assertEqual(clock.VALUE[40,40],1.)
        self.assertLess(clock.VALUE[41,40],1.)
        self.assertFalse(clock.allocate(self.nominal,set(),self.cmd,self.p))
        self.assertEqual(self.allocate(),self.allocate())

    def test_only_use_observable_information(self):
        old = self.allocate()
        self.p['ground_truth'] = np.ones(100)
        self.assertEqual(self.allocate(),old)

    def test_unknown_command(self):
        self.cmd[2:4] = self.cmd[:2]
        with self.assertRaises(ValueError):
            self.allocate()

    def test_conflict(self):
        self.extra.add(48)
        with self.assertRaises(ValueError):
            self.allocate()

    def test_tape_alignment(self):
        z = dict(servo_ticks=[48],paddle=np.zeros((200,3)),state=np.zeros((201,3,13)))
        z['paddle'][39,0] = 1.
        y,tick = clock_fit.target(z,[dict(tick=48)])
        self.assertEqual(tick,40)
        self.assertEqual(y[40],1.)
        self.assertAlmostEqual(y.sum(),1.)

    def test_counterbalancing(self):
        for split in clock_pair.old.FAMILIES:
            self.assertEqual(clock_pair.order(split,0)[::-1],clock_pair.order(split,1))
