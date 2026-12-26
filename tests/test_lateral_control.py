"""Check lateral rays and selective promotion on the held-out design."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from reach_lab import contact
from lateral_lab import actions, criteria, planner, promotion, robot


class Lateral(TestCase):
    def test_correction(self):
        origin,goal,_ = robot.protocol('paired')[2]('low')[0]
        state = origin.copy()
        state[0,:2] = [.455,.012]
        state[1:,:2] = [[.60,.06],[.60,-.09]]
        state[:,3:] = [0.,0.,0.,1.]
        geometry = contact.frame(state,robot.arm_layout('low'))
        goal = np.array([.505,.0])
        origin[0,:2] = [.41,.0]
        moves = actions.correction(state,origin,goal,geometry,.35)
        self.assertGreater(len(moves),2)
        self.assertTrue(contact.screen(geometry,moves).all())
        self.assertTrue((moves[:,3]<moves[:,1]).all())
        self.assertIn('side',{contact.primitive(c) for c in moves})
        self.assertIn('oblique',{contact.primitive(c) for c in moves})
        state[0,1] = 0.
        self.assertFalse(len(actions.correction(state,origin,goal,geometry,.35)))

    def test_second_push_no_extra_proposals(self):
        with patch.object(planner.base,'decide',return_value={'commands':[]}) as decide:
            for k in (0,1,2,3,4):
                planner.plan(None,None,5-k,(),None,'full',[1]*k)
                self.assertIs(decide.call_args.kwargs['factory'],actions.Strategy if k>=2 else None)

    def test_fold_boundaries(self):
        counts = robot.independence()
        self.assertEqual(counts['v96'],120)
        self.assertEqual(counts['v96_gate'],12)

    def test_policy_veto(self):
        def stats(n,k,b=1,ms=87.):
            return dict(layouts=n,successes=k,breaches=b,p95_ms=ms)
        gate = dict(v46=stats(12,6),full=stats(12,6))
        def select(full,upper=9.,n=30,keep=True):
            return criteria.review(gate,dict(v46=stats(108,66),full=full),keep,n,upper)['default']
        self.assertEqual(select(stats(108,76)),'full')
        for args in [(stats(108,75),),(stats(108,77,2),),(stats(108,76,1,100.),),
                     (stats(108,77),10.),(stats(108,77),9.,29),(stats(108,77),9.,31,False)]:
            self.assertEqual(select(*args),'v46')
        with TemporaryDirectory() as d, patch.object(promotion,'decide',return_value={'default':'full'}):
            self.assertEqual(promotion.active(Path(d)),'v46')
            p = Path(d)/'promotion.json'
            p.write_text('{"default":"v46"}')
            self.assertEqual(promotion.active(Path(d)),'v46')
            p.write_text('{"default":"full"}')
            self.assertEqual(promotion.active(Path(d)),'full')

    def test_hard_veto_and_selected_cache(self):
        s,g,_ = robot.protocol('gate')[2]('low')[0]
        def row(i):
            return dict(body=i%2,commands=[[.4,0.,.48,.02*i,.41]],path=[s.tolist()],
                        feasible=i!=2,cost_m=[.010,.011,-.04][i],sigma_mm=2.,risk=0.,q=0.,peak_mm=12.+5*i)
        pool = [row(i) for i in range(3)]
        data = dict(horizon=dict(finalists=pool,selected=0),estimated_friction=.3,estimated_mass=.2)
        cache = dict(endgame=None,moves=0,target_steps=[0,3])
        outputs = np.array([[0.,0.],[-.002,0.],[0.,0.]]),np.zeros(3),np.zeros(3)
        with patch.object(planner.learn,'predict',return_value=outputs):
            planner.revise(data,s,s,g,2,'noworld',cache,.1,())
        self.assertEqual(data['horizon']['selected'],1)
        self.assertEqual(cache['target_steps'],[0])
        self.assertEqual(cache['moves'],1)
        self.assertIsNone(cache['follow'])
        self.assertEqual(data['commands'],pool[1]['commands'])
