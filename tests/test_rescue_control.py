from unittest import TestCase

import numpy as np

from passage_lab import servo
from reach_lab import contact
from rescue_lab import planner,robot


class Control(TestCase):
    def test_panel_independence(self):
        d = robot.independence()
        self.assertEqual((d['v112_gate'],d['v112']),(12,120))
        self.assertEqual(robot.BLOCKS['paired'][2],('v46','full'))

    def test_support_expands_without_veto(self):
        x = np.random.default_rng(1205).random((85,4))
        cases = np.arange(len(x))
        args = x,cases%3,cases>=69,cases<4,3,True,False
        normal,cap,_ = planner.allocate(*args,False)
        expanded,budget,_ = planner.allocate(*args,True)
        more = set(expanded)-set(normal)
        self.assertTrue(set(normal)<=set(expanded))
        self.assertEqual(len(more),8)
        self.assertEqual(budget,cap+8)
        self.assertTrue(all(i<69 for i in more))
        self.assertTrue(any(i>=69 for i in normal))

    def test_reserve_does_not_duplicate_near_capacity(self):
        counts = np.arange(13)
        for adaptive in (False,True):
            ids,budget,_ = planner.allocate(np.zeros((13,4)),counts%2,counts>10,counts<5,1,
                                            adaptive,True,False)
            self.assertEqual(budget,42 if adaptive else 40)
            np.testing.assert_array_equal(ids,counts)

    def test_short_sweep(self):
        start,goal,_ = robot.protocol('paired')[2]('west')[0]
        geometry = contact.frame(start,robot.arm_layout('west'))
        u,d,turn = planner.short_contacts(start,goal,geometry,.4)
        self.assertGreater(len(u),16)
        self.assertTrue(contact.screen(geometry,u,margin=.004).all())
        self.assertLessEqual(d.max(),.030)
        self.assertGreaterEqual(d.min(),.004)
        self.assertLessEqual(np.linalg.norm(u[:,:2]-u[:,2:4],axis=1).max(),.0530001)
        subset = planner.compact(u,d,turn,np.zeros((len(u),4)))
        self.assertEqual(len(subset),16)
        self.assertEqual(len(set(map(tuple,subset))),16)

    def test_no_unnecessary_retry(self):
        for f in [dict(commands=[[1.]],horizon={}),
                  dict(commands=[],horizon=dict(finalists=[dict(feasible=True)]))]:
            with self.assertRaises(ValueError):
                planner.retry(f,None,None,None,None,None,None,None)

    def test_empty_signal_and_tail_boundary(self):
        self.assertFalse(planner.risk({}))
        for a,b,flag in [(19.,.149,False),(20.,0.,True),(0.,.15,True)]:
            plan = dict(horizon=dict(warning=dict(radius_deg=a,tail_prob=b)))
            self.assertEqual(planner.risk(plan),flag)
