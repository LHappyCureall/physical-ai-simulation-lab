"""Isolation of support, compute and feedback interventions."""
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


class Layouts(TestCase):
    def test_resets(self):
        from anchor_lab import robot
        counts = robot.independence()
        self.assertEqual([counts[k] for k in ('v104','v108_gate','v108')],[120,12,120])
        self.assertFalse(set(robot.SCENES)&set(robot.v104.SCENES))


@skipIf(torch is None,'Requires PyTorch')
class Controls(TestCase):
    @classmethod
    def setUpClass(cls):
        from anchor_lab import planner
        cls.p = planner

    def test_trigger(self):
        decide = self.p.should_restore
        self.assertFalse(decide('full',None,None,70))
        self.assertFalse(decide('full',.5,.5,70))
        self.assertFalse(decide('full',.1,.5,0))
        self.assertTrue(decide('full',.1,.5,70))
        self.assertFalse(decide('nofallback',.1,.5,70))
        with self.assertRaises(ValueError):
            decide('full',float('nan'),.5,70)

    def test_allocation(self):
        rows = np.zeros((80,4))
        rows[:,0] = np.linspace(.08,.001,len(rows))
        p = rows,np.zeros(80,int),np.arange(80)>=64,np.zeros(80,bool),3
        a,n,_ = self.p.allocate(*p,True,False,False,64)
        b,m,_ = self.p.allocate(*p,True,True,False,64)
        self.assertTrue(set(a)<=set(b))
        self.assertEqual((n,m),(28,34))
        self.assertEqual(self.p.allocate(*p,False,True,False,64)[1],40)
        c,k,_ = self.p.allocate(*p,True,False,True,64)
        np.testing.assert_array_equal(c,np.arange(64))
        self.assertEqual(k,len(c))

    def test_risk_resets_and_only_reads_the_chosen_queue(self):
        from anchor_lab.fork import advance
        cache = dict(moves=0,target_steps=[0])
        rows = [dict(radius_deg=20.,tail_prob=.02),dict(radius_deg=None,tail_prob=None)]
        h = dict(selected=0,body=0,lateral=dict(rows=rows))
        p = dict(horizon=h,commands=[[.4,0.,.52,.01,.45]])
        advance(cache,p,1)
        self.assertTrue(cache['cautious'])
        h['selected'] = 1
        advance(cache,p,2)
        self.assertFalse(cache['cautious'])
        rows[1]['tail_prob'] = .15
        self.assertTrue(self.p.risk(p))
        self.assertFalse(self.p.risk(dict(commands=[])))

    def test_servo_rate(self):
        from passage_lab import servo
        h = dict(selected=0,body=0,stage='align',vector=dict(mode='full',cautious=False),
                 finalists=[dict(raw_peaks_mm=[[4.]])])
        p = dict(horizon=h,commands=[[.4,0.,.5,0.,.45]],sigma_mm=1.)
        self.assertIs(servo.select('full',2,p),servo.Sparse)
        h['vector']['cautious'] = True
        self.assertIs(servo.select('full',2,p),servo.Feedback)
        h['body'] = 1
        self.assertIsNone(servo.select('full',2,p))

    def test_exploration_exclusion(self):
        from anchor_lab import explore
        for s in explore.DESIGN:
            panel = explore.schedule(s)['cases']
            excluded = explore.read(explore.robot.ROOT/'forks'/s/'schedule.json')['cases']
            ids = {r['case'] for r in panel}
            self.assertEqual(len(ids),6)
            self.assertTrue(ids<=set(range(22))-{r['case'] for r in excluded})
            self.assertEqual(3,sum(r['order'][0]=='factual' for r in panel))
