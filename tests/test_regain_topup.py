import unittest
import numpy as np
from regain_lab import topup
from reach_lab import contact


class TestTopUp(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((3,7))
        self.state[:,6] = 1.
        self.state[:,:2] = [[.49,0.],[.61,.095],[.61,-.095]]
        self.goal = np.array([.52,0.])
        self.hint = dict(request=True,supported=True,xy_mm=[27.,1.],amount_mm=21.,confidence=.7)

    def runout(self,brake=True,**changes):
        geom = contact.frame(self.state,[np.zeros((1,2))]*3)
        e = dict(stop_latched=brake,runout173=dict(self.hint,**changes))
        return topup.propose(self.state,self.state,self.goal,.35,geom,e)

    def test_accept(self):
        r = self.runout()
        self.assertTrue(r['confirmed'])
        self.assertEqual(len(r['commands']),2)
        self.assertTrue(all(c[2]>c[0] for c in r['commands']))

    def test_cancel(self):
        for kw in [dict(xy_mm=[-21.,0.]),dict(amount_mm=42.),dict(confidence=.2),
                   dict(supported=False),dict(brake=False),dict(request=False)]:
            self.assertFalse(self.runout(**kw)['commands'])
        self.goal[0] = .497
        self.assertFalse(self.runout()['commands'])

    def test_sweep(self):
        self.state[1,:2] = [.46,0.]
        self.assertFalse(self.runout()['commands'])
