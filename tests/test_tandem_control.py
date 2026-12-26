"""Second-push search and joint V100 decision invariants."""
import unittest
from itertools import product

import numpy as np

from tandem_lab import planner,explore,robot,fork
from lateral_lab import criteria


def option(body=0,cost=.01,feasible=True,u=1.,peak=8.):
    return dict(body=body,cost_m=cost,commands=[[0.,0.,.05,.01,u]],feasible=feasible,
                peak_mm=peak,sigma_mm=1.,path=[np.zeros((3,7)).tolist()])


def choice(rows):
    return dict(commands=rows[0]['commands'],horizon=dict(selected=0,finalists=rows,lateral=dict(prior=0)))


class Control(unittest.TestCase):
    def test_alternative(self):
        rows = [option(),option(cost=.011,u=2),option(1,.07,u=3),option(1,.02,False,u=4)]
        p = choice(rows)
        self.assertEqual(explore.contrast(p)[-1],2)
        self.assertEqual(fork.choices(p),(1,0,2))
        p['horizon']['lateral']['prior'] = 1
        self.assertEqual(fork.choices(p),(0,0,1))
        rows[2]['peak_mm'] = 21.
        self.assertEqual(explore.contrast(p)[-1],1)
        rows[1]['commands'] = rows[0]['commands']
        self.assertIsNone(explore.contrast(p))

    def test_goal_disk_and_whole_path(self):
        origin = np.zeros((3,7))
        origin[0,0] = -.12
        rows = [option() for _ in range(4)]
        rows[1]['path'][0][0][:2] = [.006,.006]
        rows[2]['path'][0][0][:2] = [-.016,0.]
        rows[3]['peak_mm'] = 19.
        a = planner.exposure(rows,origin,np.zeros(2))
        np.testing.assert_array_equal(a[0],[0.,0.])
        self.assertGreater(a[1,0],0.)
        self.assertGreater(a[2,0],a[1,0])
        self.assertGreater(a[3,1],0.)

    def test_shortcut_accounts_for_ablations(self):
        rows = [dict(joint_m=0.,geometry_m=0.,spill_m=0.,value_m=0.) for i in range(3)]
        pool = [option(),option(),option(feasible=False)]
        self.assertFalse(planner.separated(pool,rows,[0.,.002,.1]))
        self.assertTrue(planner.separated(pool,rows,[0.,.0021,.001]))
        rows[0].update(joint_m=.002,value_m=-.002)
        self.assertFalse(planner.separated(pool,rows,[0.,.003,.1]))

    def test_bound_preserves_all_winners(self):
        rng = np.random.default_rng(117)
        accepted = 0
        for _ in range(100):
            values = rng.uniform(-.005,.005,(4,3))
            base,joint,value = values.T
            rows = [dict(joint_m=j,value_m=v,spill_m=0.,geometry_m=0.) for _,j,v in values]
            if planner.separated([option()]*4,rows,base):
                accepted+=1
                for cost in [base,base+joint,base+value,base+joint+value]:
                    for delta in product([-.001,.001],repeat=4):
                        self.assertEqual(np.argmin(cost),np.argmin(cost+delta))
        self.assertGreater(accepted,0)

    def test_novel(self):
        counts = robot.independence()
        self.assertEqual([counts[a] for a in ('v100_gate','v100')],[12,120])
        self.assertEqual(robot.BLOCKS['paired'][1]*len(robot.FAMILIES),108)

    def test_promotion(self):
        def panel(n,b,a):
            return {key:dict(layouts=n,successes=i,p95_ms=90.,breaches=0)
                    for key,i in [('v46',b),('full',a)]}
        gate,test = panel(12,5,6),panel(108,70,76)
        self.assertEqual(criteria.review(gate,test,True,30,9.99)['default'],'full')
        for n,upper in [(29,9.),(31,10.)]:
            self.assertEqual(criteria.review(gate,test,True,n,upper)['default'],'v46')
        self.assertFalse(criteria.review(gate,panel(108,70,75),True,30,8.)['checks']['joint'])
        test['full']['p95_ms'] = 100.
        self.assertFalse(criteria.review(gate,test,True,30,8.)['checks']['latency'])
