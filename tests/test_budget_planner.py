"""Check physical screening, remaining-step costs, and safe randomization."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from budget_lab import planner,robot,search,promotion
from reach_lab import contact


def option(x=.5,cost=.02,feasible=True,body=0):
    path = np.zeros((1,3,7))
    path[0,0,0] = x
    return dict(cost_m=cost,base_cost_m=cost,commands=[[x,0.,x+.03,0.,.4]],
                feasible=feasible,body=body,path=path.tolist(),sigma_mm=2.,
                predicted_hit_mass=.1,onset_cost_m=0.)


class BudgetControl(unittest.TestCase):
    def test_distinct_shapes_and_layouts(self):
        counts = robot.independence()
        self.assertEqual(sum(counts.values()),988)
        self.assertEqual(counts['v60'],116)
        for name in robot.FAMILIES:
            shape = robot.arm_layout(name)[0]
            self.assertIn(len(shape),(6,7))
            np.testing.assert_allclose(shape.mean(0),0.,atol=1.e-10)

    def test_choice(self):
        pool = [option(),option(),option(.51),option(cost=-1.,feasible=False),option(.53,.050)]
        _,p = planner.choose(pool,'explore',17)
        np.testing.assert_allclose(p,[.35+.65/4,.65/4,.65/2,0.,0.])
        self.assertEqual(planner.choose(pool,'full',17)[0],0)
        self.assertIsNone(planner.choose([option(feasible=False)],'explore',2)[0])
        self.assertIsNone(planner.choose([],'full',2)[0])

    def test_no_free_obstacle_step(self):
        goal = np.array([.54,0.])
        state = np.zeros((3,7))
        state[0,0] = .50
        for mode,delta in [('full',.015),('nobudget',0.)]:
            pool = [option(),option(body=1)]
            planner.adjustment(pool,np.zeros((2,2)),state,goal,2,mode)
            self.assertAlmostEqual(pool[1]['cost_m']-pool[0]['cost_m'],delta)
        pool = [option(.50),option(.532)]
        planner.adjustment(pool,np.zeros((2,2)),state,goal,1,'full')
        self.assertGreater(pool[0]['underpush_cost_m'],pool[1]['underpush_cost_m'])

    def test_trim_and_follow_through(self):
        u = np.arange(200).reshape(40,5)
        labels = np.repeat([0,1],20)
        _,b = search.trim(u,labels,12,5)
        np.testing.assert_array_equal(np.bincount(b),[12,5])
        s,g,_ = robot.protocol('round1')[2]('low')[0]
        geom = contact.frame(s,robot.arm_layout('low','round1'))
        cmd = search.follow_through(s,g,geom,.5)
        self.assertTrue(len(cmd)>0)
        self.assertTrue(contact.screen(geom,cmd).all())

    def test_conditional_promotion(self):
        a = dict(successes=3,trials=8,breaches=1,p95_ms=98.)
        b = dict(a,successes=5)
        self.assertEqual(promotion.decide(a,b)['active'],'full')
        for diff in (dict(successes=3),dict(p95_ms=100.),dict(breaches=2)):
            self.assertEqual(promotion.decide(a,dict(b,**diff))['active'],'v46')
        with self.assertRaises(ValueError):
            promotion.decide(a,dict(b,p95_ms=float('nan')))
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(promotion.active(Path(root)),'v46')
