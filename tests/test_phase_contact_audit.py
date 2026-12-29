"""V140. Verify fixed-pool repricing, outcomes and bootstrap differences."""
import unittest
import numpy as np
from phase_lab import contact_audit as audit


def fees(total,risk=0.,rl=0.,sweep=False,tip=False,block=False):
    return dict(total_m=total,risk_m=risk,rl_m=rl,sweep_block=sweep,
                tip_block=tip,risk_block=block)


def contact(x):
    return dict(body=0,commands=[[.36,.03,x,.01,.41]])


class Audit(unittest.TestCase):
    def test_repricing_preserves_the_other_vetoes(self):
        costs = [fees(.012),fees(.018,.007),fees(.016,rl=.006),fees(.001,sweep=True),
                 fees(.002,tip=True),fees(.008,block=True),None]
        self.assertEqual(audit.select(costs),0)
        self.assertEqual(audit.select(costs,'risk'),5)
        self.assertEqual(audit.select(costs,'rl'),2)
        self.assertEqual(audit.select(costs,'both'),5)
        self.assertIsNone(audit.select(costs[3:]))
        self.assertRaises(ValueError,audit.select,costs,'unknown')

    def test_queue_and_first_contact_can_differ(self):
        fees_ = [fees(.012),fees(.018,.007),fees(.016,rl=.006)]
        pool = [contact(.49),contact(.49),contact(.50)]
        result = audit.sensitivity(fees_,pool,0,0)
        self.assertTrue(result['risk']['queue'])
        self.assertFalse(result['risk']['contact'])
        self.assertTrue(result['rl']['issued'])
        self.assertAlmostEqual(result['rl']['delta_mm'],10.)
        self.assertFalse(audit.sensitivity(fees_,pool,0,None)['rl']['issued'])
        self.assertRaises(ValueError,audit.sensitivity,fees_,pool,1,0)

    def test_all_changed_attributions_require_review(self):
        for field in ('breach','xy_mm'):
            x = dict(breach=.10,xy_mm=[[.5,.1]])
            self.assertRaises(ValueError,audit.compare_prediction,x,dict(x,**{field:0.}))
        self.assertRaises(ValueError,audit.compare_prediction,x,{})

    def test_bootstrap_resamples_whole_layouts(self):
        q = dict(breach=.5,breach_raw=.75,xy_mm=np.zeros((5,3,2)).tolist(),
                 approach_mm=0.,push_mm=1.,lift_mm=0.,settle_mm=0.)
        item = dict(prediction=q,xy_mm=q['xy_mm'],drift_mm=[0.,2.,0.,0.],
                    guide=np.zeros(34).tolist())
        trials = [dict(split=s,reviews=[{'execution':item}]*(i+1))
                  for s in audit.robot.FAMILIES for i in range(2)]
        bounds = audit.intervals(trials,.25)
        np.testing.assert_allclose(bounds['peak_minus_guide_mm'],[-1.,-1.])
        np.testing.assert_allclose(bounds['brier_minus_raw'],[-.3125,-.3125])
        np.testing.assert_allclose(bounds['brier_minus_constant'],[.1875,.1875])
