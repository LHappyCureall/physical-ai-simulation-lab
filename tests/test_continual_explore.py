"""V50 exploration, feedback reliability and held-out validation invariants."""
from copy import deepcopy
from unittest.mock import patch
import unittest

import numpy as np

from continual_lab import explore, explore_score
from discovery_lab import model
from pose_lab.audit import read


class GuardedExploration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stem = explore_score.HISTORICAL/'low/explore-000'
        cls.log = read(stem.with_suffix('.json'))
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            cls.obs,cls.goal = z['observed'],z['goal']

    def candidate(self,i,*,cost=.001,peak=12.,sigma=1.,hit=.1,body=0,feasible=True):
        f = deepcopy(self.log['plans'][1]['horizon']['finalists'][0])
        f['commands'][0][0] += i*.001
        f.update(feasible=feasible,body=body,cost_m=cost,peak_mm=peak,sigma_mm=sigma,
                 predicted_hit_mass=hit)
        return f

    def test_fresh_design_excludes_previous_resets(self):
        self.assertEqual(explore.independence()['v50'],24)
        for s,seed in [('low',50062),('high',50063)]:
            meta = explore.schedule(s)
            self.assertEqual(meta['seeds'],dict(explore=seed,test=seed+10))
            self.assertEqual(meta['test_role'],'validation')
            self.assertEqual(len(meta['recordings']),12)
            self.assertEqual(meta['recordings'][8],'test-000')

    def test_cost_breach_body_and_predicted_margin_guards(self):
        pool = [self.candidate(0,cost=0.),self.candidate(1,cost=.008),
                self.candidate(2,peak=16.),self.candidate(3,body=1),
                self.candidate(4,feasible=False),self.candidate(5,sigma=7.)]
        h = dict(finalists=pool,selected=0,cap=3)
        pick,options = explore.choose(h,self.obs[1],self.goal,explore.Robust())
        self.assertEqual([r['index'] for r in options],[0,5])
        self.assertEqual(pick,5)
        pool[0]['peak_mm'] = 17.
        pool[2]['peak_mm'] = 19.
        _,options = explore.choose(h,self.obs[1],self.goal,explore.Robust())
        self.assertNotIn(2,[r['index'] for r in options])
        h['selected'] = 3
        self.assertEqual(explore.choose(h,self.obs[1],self.goal,explore.Robust()),(3,[]))

    def test_terminal_hit_retained(self):
        h = dict(finalists=[self.candidate(0,cost=0.,hit=.5),self.candidate(1,sigma=8.)],selected=0,cap=1)
        winner,options = explore.choose(h,self.obs[1],self.goal,explore.Robust())
        self.assertEqual(winner,0)
        self.assertEqual(len(options),1)
        h['finalists'][0]['predicted_hit_mass'] = .4
        h['finalists'][1]['cost_m'] = .0021
        self.assertEqual(len(explore.choose(h,self.obs[1],self.goal,explore.Robust())[1]),1)

    def test_large_innovation_downweighted_and_frozen(self):
        x = np.ones(model.WIDTH)
        y = np.array([.02,.02,.15])
        a,b = explore.Robust(),model.Residual()
        a.update(x,y)
        b.update(x,y)
        self.assertLess(a.weight,1.)
        self.assertLess(np.linalg.norm(a.weights()),np.linalg.norm(b.weights()))
        a.freeze()
        with self.assertRaises(RuntimeError):
            a.update(x,y)

    def test_changed_action_preserves_raw_nominal_prediction(self):
        agent = explore.Agent()
        agent.begin('explore',0)
        plan = deepcopy(self.log['plans'][1])
        plan.pop('exploration')
        plan.pop('visual_model')
        pool = [self.candidate(0,cost=0.),self.candidate(1,cost=.001,sigma=8.)]
        pool[1]['path'][0][0][1] += .0001
        plan['horizon'].update(selected=0,finalists=pool,body=0,cap=3)
        agent.model.update(np.ones(model.WIDTH),np.array([.002,.001,.06]))
        with patch.object(explore.planner.baseline,'plan',return_value=plan):
            out = agent.plan(self.obs[1],self.goal,4,[None,None,{}],None,'explore',[None])
        self.assertEqual(out['exploration']['selected'],1)
        self.assertEqual(out['predicted'][0],pool[1]['path'][0])
        self.assertEqual(out['commands'][0],pool[1]['commands'][0])
        self.assertNotEqual(out['visual_model']['pose'],out['predicted'][0])
        agent.finish(self.obs[2])
        self.assertEqual(len(agent.feedback),1)
        self.assertGreater(agent.feedback[0]['weight'],0.)

    def test_validation_keeps_all_v46_fields_and_freezes_updates(self):
        agent = explore.Agent()
        agent.model.freeze()
        agent.begin('test',0)
        plan = deepcopy(self.log['plans'][1])
        plan.pop('exploration')
        plan.pop('visual_model')
        with patch.object(explore.planner.baseline,'plan',return_value=deepcopy(plan)):
            out = agent.plan(self.obs[1],self.goal,4,[None,None,{}],None,'test',[None])
        out.pop('visual_model')
        self.assertEqual(plan,out)
        agent.finish(self.obs[2])
        self.assertEqual(agent.model.count,0)
        self.assertEqual(agent.feedback,[])

    def test_missing_neighbor_does_not_discard_visible_target(self):
        learner = explore.Agent()
        learner.begin('explore',0)
        p = self.obs[1].copy()
        u = np.asarray(self.log['plans'][1]['commands'][0])
        learner.pending = (1,u,p,np.ones(model.WIDTH))
        measured = self.obs[2].copy()
        measured[1] = np.nan
        learner.finish(measured)
        self.assertEqual(learner.model.count,1)
        self.assertTrue(np.isfinite(learner.feedback[0]['observed_residual']).all())
