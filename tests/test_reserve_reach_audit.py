"""Reject confused queue, action and layout denominators in the V116 reach audit."""
from unittest import TestCase

import numpy as np

from reserve_lab import reach_audit as audit


def sample():
    cmd = [0.,.1,.2,.3,.4]
    pred = dict(success=.51,shortfall_mm=7.,progress_mm=11.,urgency=.2)
    rec = dict(active=True,reach=pred,candidates=[cmd],offered=1,kept=1,selected=True)
    vector = dict(candidates=8,indices=[0,1,7],retained=3)
    queue = dict(body=0,commands=[cmd],feasible=True,early=True)
    return dict(reserve=rec,vector=vector,finalists=[queue,queue.copy()],selected=0),cmd,pred


class Audit(TestCase):
    def test_empty_contact_pool_still_consumes_decision(self):
        state = np.zeros((3,3,13))
        z = dict(state=state,ticks=np.arange(3),observed=state[:,:,:7],actions=np.zeros((2,5)),
                 goal=np.array([.08,0.]))
        plan = dict(estimated_friction=.37,commands=[],reason='no admissible contact')
        log = dict(split='west',case=20,mode='v112',plans=[{},{},plan],status='planner stop')
        row = audit.trial(audit.reach.load(),'west',20,'v112',log,z)[3]
        self.assertTrue(row['empty_pool'])
        self.assertIsNone(row['command'])
        self.assertEqual(row['observed']['progress_mm'],0.)

    def test_lost_post_action_pose_keeps_executed_push(self):
        state = np.zeros((4,3,13))
        state[:,0,0] = np.arange(4)*.020
        observed = state[:,:,:7].copy()
        observed[-1,1] = np.nan
        z = dict(state=state,ticks=np.arange(4),observed=observed,actions=np.zeros((3,5)),
                 goal=np.array([.09,0.]))
        queue = dict(feasible=True,commands=[[0.]*5],path=state[-1:,:,:7].tolist())
        plan = dict(estimated_friction=.30,horizon=dict(selected=0,finalists=[queue]))
        log = dict(split='west',case=1,mode='v112',plans=[{},{},plan],status='lost pose')
        rows = audit.trial(audit.reach.load(),'west',1,'v112',log,z)
        self.assertEqual(list(rows),[3])
        self.assertFalse(rows[3]['next_pose_complete'])
        self.assertAlmostEqual(rows[3]['observed']['progress_mm'],20.)
        self.assertAlmostEqual(rows[3]['observed']['shortfall_mm'],20.)

    def test_repeated_prefix(self):
        h,cmd,p = sample()
        result = audit.admissions(h,p,cmd)
        self.assertEqual(result['reviewed'],2)
        self.assertEqual(result['feasible_unique'],1)
        self.assertTrue(result['issued'])
        row = dict(early=result,observed=p,search=p,command=p,action=cmd,quota_mm=5.,
                   quota_shortfall_mm=0.,retry=False)
        counts = audit.summary([row])
        self.assertEqual(counts['early']['reviewed'],2)
        self.assertEqual(counts['funnel']['reviewed'],1)
        h['finalists'][1]['early'] = False
        with self.assertRaises(ValueError):
            audit.admissions(h,p,cmd)

    def test_retry_cannot_inherit_early_dispatch(self):
        h,cmd,p = sample()
        h['rescue'] = dict(primary=dict(finalists=[dict(h['finalists'][0],feasible=False)]))
        with self.assertRaises(ValueError):
            audit.admissions(h,p,cmd)
        h['finalists'][0]['early'] = False
        h['reserve']['selected'] = False
        result = audit.admissions(h,p,cmd)
        self.assertEqual(result['feasible'],0)
        self.assertFalse(result['issued'])

    def test_match_both_arms_and_count_stops(self):
        truth = dict(success=False,progress_mm=0.,shortfall_mm=21.,urgency=True)
        a = dict(centers=[[0.,0.]]*3,action=None,observed=truth,quota_shortfall_mm=7.)
        b = dict(a,action=[0.,.01,.02,.03,.0],early=dict(issued=True))
        row = dict(split='east',case=1,push=3,v112=a,full=b)
        result = audit.paired([row,dict(row,v112=None)])
        self.assertEqual(result['matched'],1)
        self.assertEqual(result['changed_early'],1)
        self.assertEqual(result['nearest'][0]['max_center_delta_mm'],0.)
