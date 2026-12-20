"""Independent verification of V68 frozen-policy reranking and switch counts."""
from copy import deepcopy
import unittest

import numpy as np

from fork_lab import learn,policy_audit as audit,robot


class PolicyAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {s:learn.load(robot.ROOT/'learning'/s) for s in audit.STAGES}
        path = robot.ROOT/'qualify/low/full-000.json'
        cls.plan = audit.read(path)['plans'][1]
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
            cls.obs,cls.goal,cls.actions = z['observed'],z['goal'],z['actions']

    def decision(self,plan=None,action=None,models=None):
        return audit.decision(self.plan if plan is None else plan,
                              self.actions[1] if action is None else action,
                              self.obs[1],self.obs[0],self.goal,1,
                              self.models if models is None else models)

    def test_qualification_needs_all_three_frozen_models(self):
        d = self.decision()
        self.assertEqual(set(d['queue']),set(audit.STAGES)|{'nolearn'})
        self.assertEqual(d['queue']['round2'],self.plan['horizon']['selected'])
        np.testing.assert_allclose(d['command']['round2'],self.actions[1])
        with self.assertRaises(AssertionError):
            self.decision(models=dict(self.models,round2=self.models['seed']))
        with self.assertRaises(AssertionError):
            self.decision(action=self.actions[1]+.001)

    def test_reject_changed_costs_and_logged_selector(self):
        plan = deepcopy(self.plan)
        plan['horizon']['finalists'][0]['reach_cost_m'] += .0001
        with self.assertRaises(AssertionError):
            self.decision(plan=plan)
        plan = deepcopy(self.plan)
        plan['horizon']['selected'] = None
        with self.assertRaises(ValueError):
            self.decision(plan=plan)

    def test_same_command_can_have_different_suffixes(self):
        rows = [dict(queue={'a':0,'b':1},body={'a':0,'b':0},command={'a':[1],'b':[1]},layout='low-001'),
                dict(queue={'a':0,'b':1},body={'a':0,'b':1},command={'a':[1],'b':[2]},layout='low-001'),
                dict(queue={'a':1,'b':0},body={'a':1,'b':1},command={'a':[3],'b':[4]},layout='low-001')]
        c = audit.counts(rows,'a','b')
        self.assertEqual((c['decisions'],c['queue_changes'],c['command_changes']),(3,3,2))
        self.assertEqual((c['body_changes'],c['layouts'],c['layouts_changed']),(1,1,1))
        self.assertAlmostEqual(c['command_rate'],2/3)
        self.assertIsNone(audit.counts([],'a','b')['command_rate'])

    def test_bootstrap_keeps_families_and_layouts_together(self):
        def row(key,push):
            return dict(layout=key,push=push,target=0.,success=False,
                        scores=dict(seed=(.5,.5),round2=(0.,0.)))
        rows = [row('low-000',2),row('low-000',5),row('east-000',3)]
        rows[-1]['scores']['seed'] = (0.,0.)
        ids = ['low-000','east-000']
        report = audit.paired_errors(rows,ids,draws=100)
        np.testing.assert_allclose(report['brier']['ci95'],[-1./6]*2)
        np.testing.assert_allclose(report['late_brier']['ci95'],[-.25]*2)
        np.testing.assert_allclose(report['return_rmse']['ci95'],[-np.sqrt(1./6)]*2)
        no_late = audit.paired_errors(rows[:1],ids,draws=100)
        self.assertIsNone(no_late['late_brier']['ci95'])
        with self.assertRaises(ValueError):
            audit.paired_errors(rows,ids*2,draws=10)

    def test_empty_pool_cannot_be_executed(self):
        h = dict(finalists=[],learning=dict(mode='full',behavior_p=[]),selected=None)
        plan = dict(horizon=h,commands=[])
        self.assertIsNone(audit.decision(plan,None,self.obs[1],self.obs[0],self.goal,1,self.models))
        with self.assertRaises(ValueError):
            self.decision(plan=plan)


if __name__=='__main__':
    unittest.main()
