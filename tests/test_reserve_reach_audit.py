"""Reject confused queue, action and layout denominators in the V116 reach audit."""
from unittest import TestCase

from reserve_lab import reach_audit as audit


def sample():
    cmd = [0.,.1,.2,.3,.4]
    pred = dict(success=.51,shortfall_mm=7.,progress_mm=11.,urgency=.2)
    rec = dict(active=True,reach=pred,candidates=[cmd],offered=1,kept=1,selected=True)
    vector = dict(candidates=8,indices=[0,1,7],retained=3)
    queue = dict(body=0,commands=[cmd],feasible=True,early=True)
    return dict(reserve=rec,vector=vector,finalists=[queue,queue.copy()],selected=0),cmd,pred


class Audit(TestCase):
    def test_repeated_prefix(self):
        h,cmd,p = sample()
        result = audit.admissions(h,p,cmd)
        self.assertEqual(result['reviewed'],2)
        self.assertEqual(result['feasible_unique'],1)
        self.assertTrue(result['issued'])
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
