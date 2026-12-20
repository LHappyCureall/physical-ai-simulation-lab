"""Controller invariants independent of simulator assets."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from clearance_lab import planner, robot, search, promotion
from reach_lab import contact


def option(x,body=0):
    pose = np.zeros((1,3,7))
    pose[0,0,0] = x
    return dict(cost_m=.02,base_cost_m=.02,commands=[[x,0.,x+.03,0.,.4]],
                feasible=True,body=body,path=pose.tolist(),sigma_mm=2.,
                predicted_hit_mass=.1,onset_cost_m=0.)


class TestClearanceController(unittest.TestCase):
    def test_reach_control(self):
        s = np.zeros((3,7))
        s[0,0] = .50
        goal = np.array([.54,0.])
        for mode in ('full','noreach'):
            pool = [option(.519),option(.519)]
            planner.adjust(pool,np.array([[0,0,.15],[0,0,.85]]),s,goal,2,mode)
            self.assertEqual(pool[0]['cost_m']>pool[1]['cost_m'],mode=='full')
            self.assertLessEqual(abs(pool[0]['reach_cost_m']),.0045)
        with self.assertRaises(ValueError):
            planner.adjust([option(.519)],np.array([[0,0,1.1]]),s,goal,2,'full')

    def test_contact_access(self):
        total = 0
        for family in robot.FAMILIES:
            geom = robot.arm_layout(family)
            s,g,_ = robot.protocol('paired')[2](family)[0]
            frame = contact.frame(s,geom)
            for left in (1,2,3):
                for mode in ('noexpand','full'):
                    strategy = search.Strategy(s,s,g,geom,left,mode,.31)
                    u,b = strategy.initial(frame,dict(follow=None,moves=0),left)
                    t = strategy.settings()
                    n = t['extra_rays']
                    self.assertEqual(t['adaptive'],left<=2 and mode=='full')
                    if n:
                        self.assertTrue(t['adaptive'])
                        self.assertTrue(contact.screen(frame,u[-n:],.006).all())
                        self.assertFalse(b[-n:].any())
                        total+=n
        self.assertGreater(total,0)

    def test_policy_gate(self):
        base = dict(successes=6,breaches=1,executed=10,early=0,p95_ms=105.,trials=10)
        new = dict(base,successes=7,p95_ms=90.)
        self.assertEqual(promotion.decide(base,new)['active'],'full')
        for change in (dict(early=1),dict(executed=9),dict(breaches=2),
                       dict(p95_ms=100.),dict(successes=6)):
            self.assertEqual(promotion.decide(base,dict(new,**change))['active'],'v46')
        with self.assertRaises(ValueError):
            promotion.decide(base,dict(new,trials=9))
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(promotion.active(Path(d)),'v46')
