"""Checks on retrospective Monte Carlo labels, pool substitutions and matched starts."""
from unittest import TestCase

import numpy as np

from finale_lab import value,value_audit as audit,value_data


class Counterfactual(TestCase):
    def test_audit_and_training_targets_agree(self):
        state = np.zeros((11,3,13))
        state[:,0,0] = np.arange(11)*.01
        z = dict(state=state,goal=np.array([.115,0.]),ticks=np.arange(0,11,2),actions=np.zeros((5,5)))
        for excursion in (0.,.021):
            state[5,1,0] = excursion
            for j,y in value_data.labels(z).items():
                observed = audit.labels(z,j)
                np.testing.assert_allclose([observed[k] for k in value.OUTPUTS],y*value.SCALE)

    def test_reprice_keeps_infeasible_out(self):
        pred = dict(success=np.array([.7,.4,.9]),miss_mm=np.array([1.,2.,0.]))
        pred['return'] = np.array([.7,-.2,.9])
        fee = -.006*value.utility(pred)
        pool = []
        for i in range(3):
            item = dict(success=pred['success'][i],miss_mm=pred['miss_mm'][i],
                        return_value=pred['return'][i],return_m=fee[i])
            pool.append(dict(body=0,commands=[[i,0,0,0,.4]],feasible=i<2,
                             cost_m=fee[i],finish120=item))
        models = dict(weights=pred,control={k:v[[1,0,2]] for k,v in pred.items()})
        rank = audit.reprice(pool,0,models)
        self.assertEqual(rank['control'],1)
        self.assertTrue(rank['changed_action'])
        pool[1]['commands'] = pool[0]['commands']
        rank = audit.reprice(pool,0,models)
        self.assertFalse(rank['changed_action'])
        self.assertTrue(rank['changed_queue'])

    def test_matched_pair_requires_all_bodies(self):
        prior = {'success':.25,'return':-.3,'miss_mm':2.}
        candidate = {'success':.75,'return':1.,'miss_mm':0.}
        row = dict(v116=dict(action=[0.]*5,weights=prior,control=candidate,actual=prior),
                   full=dict(action=[.01]*5,weights=candidate,control=prior,actual=candidate))
        a = np.zeros((3,7))
        a[:,6] = 1.
        b = a.copy()
        b[:,6] = -1.
        sample = dict(contrast=audit.contrast(row,[a,b]))
        stats = audit.paired([sample])
        self.assertEqual(stats['correct'],dict(weights=1,control=0))
        b[2,0] += .0021
        self.assertFalse(audit.contrast(row,[a,b])['matched'])
