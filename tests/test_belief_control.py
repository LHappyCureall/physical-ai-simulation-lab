"""Safety and attribution tests for the V152 branch learner and controller."""
import unittest

import numpy as np

from belief_lab import criteria,forks,planner,replay,returns,returns_fit,robot


class Control(unittest.TestCase):
    def test_score_gradient(self):
        rng = np.random.default_rng(152)
        x = rng.normal(size=(6,2,returns.D))
        w = .1*rng.normal(size=returns.D)
        reward = rng.normal(size=(6,2))
        y,grad = returns_fit.objective(w,x,reward)
        self.assertTrue(np.isfinite(y))
        for e,g in zip(1.e-6*np.eye(len(w)),grad):
            fd = (returns_fit.objective(w+e,x,reward)[0]-returns_fit.objective(w-e,x,reward)[0])/2.e-6
            self.assertAlmostEqual(fd,g,places=7)

    def test_exclude_neighbor_and_late_actor(self):
        net = dict(critic=np.zeros(returns.D),actor=np.arange(returns.D))
        x = np.zeros((3,65))
        x[:,26] = [.02,.03,.06]
        for remaining in (4,3,2,1):
            x[:,0] = remaining
            data = [dict(gain=.1,dual=1.,prob=.1,target=t) for t in (True,True,False)]
            a,b,c = returns.values(net,x,data)
            self.assertEqual(c['gain'],.1)
            self.assertFalse(c['branch']['actor'])
            self.assertAlmostEqual(a['gain']+b['gain'],.2)
            self.assertEqual(a['gain']!=b['gain'],remaining==4)
            self.assertLessEqual(abs(a['branch']['change']),.30)
            self.assertEqual(a['prior'],dict(gain=.1,dual=1.,prob=.1))

    def test_unavailable_alternatives(self):
        p = dict(horizon=dict(finalists=[]),descent128=dict(proposed=0,rows=[]))
        for x,body,veto,valid in [(0,0,False,True),(.001,0,False,True),(.02,1,False,True),
                                  (.01,0,True,True),(.02,0,False,False)]:
            p['horizon']['finalists'].append(dict(body=body,feasible=valid,commands=[[x,0,0,0,1.]]))
            p['descent128']['rows'].append(dict(blocked=veto))
        self.assertIsNone(forks.options(p))
        p['descent128']['rows'][3]['blocked'] = False
        self.assertEqual(forks.options(p),[0,3])

    def test_uncertainty_increases_fee_without_revoking_veto(self):
        def fee(drift,missing,mode='full'):
            row = dict(blocked=True,fee_m=.003,prob=.4,phase=dict(peak_mm=17.,breach=.3))
            planner.surcharge(row,drift,dict(vision_sigma_mm=.1,vision_missing=missing),3,mode)
            self.assertTrue(row['blocked'])
            self.assertLessEqual(row['fee_m'],.007)
            return row['fee_m']
        self.assertGreater(fee(6,2),fee(6,0))
        self.assertGreater(fee(19,0),fee(6,0))
        self.assertEqual(fee(19,2,'norisk'),.003)
        self.assertEqual(fee(6,2,'nofilter'),fee(6,0,'nofilter'))
        with self.assertRaises(ValueError):
            fee(float('nan'),1)

    def test_discrete_replay(self):
        event = dict(vision_missing=1,joint_active=False,joint_forward_mm=1.)
        replay.event_match([event],[dict(event,joint_forward_mm=1.+1.e-8)],'test')
        with self.assertRaises(ValueError):
            replay.event_match([event],[dict(event,vision_missing=0)],'test')
        with self.assertRaises(ValueError):
            replay.event_match([event],[dict(event,joint_active=0)],'test')

    def test_roster_and_promotion(self):
        first = [robot.order(robot.PAIR,s,i)[0] for s in robot.FAMILIES for i in range(27)]
        self.assertEqual(first.count('v148'),54)
        def panel(n,x,y):
            return {k:dict(layouts=n,successes=s,p95_ms=79.,breaches=0)
                    for k,s in zip(robot.PAIR,(x,y))}
        a,b = panel(12,6,7),panel(108,80,82)
        self.assertEqual(criteria.review(a,b,24,30,9.9,12)['default'],'full')
        for params in ((23,30,9.,12),(24,29,9.,12),(24,30,10.,12),(24,30,9.,11)):
            self.assertEqual(criteria.review(a,b,*params)['default'],'v46')
        for x,y in ((80,81),(82,82)):
            self.assertEqual(criteria.review(a,panel(108,x,y),24,30,9.,12)['default'],'v46')
