"""Guard against swapping exposure costs along with the two learned scores."""
from unittest import TestCase

import numpy as np

from tandem_lab import learn,learn_audit


def proposal(y):
    pose = np.zeros((3,7))
    pose[0,:2] = [.09,y]
    return dict(feasible=True,path=[pose.tolist()],commands=[[.01,0.,.06,y,.4]],
                body=0,risk=.2,q=.6,sigma_mm=3.,predicted_hit_mass=.7,raw_peaks_mm=[[4.]]*5)


class Audit(TestCase):
    def test_unchanged_terms(self):
        models = {name:{k:np.zeros(shape) for k,shape in learn.SHAPES.items()}
                  for name in learn_audit.NAMES}
        state,origin = np.zeros((2,3,7))
        state[0,:2] = .06,.025
        goal = np.array([.10,0.])
        pool = [proposal(.003),proposal(.017),proposal(.05)]
        pool[2].update(feasible=False)
        args = (state,origin,goal,4,.3,.2)
        fees,outputs = learn.predict(models['weights'],pool,*args,diagnostics=True)
        rows = []
        old = [dict(total_m=x) for x in (.01,.011,-.1)]
        for i,(f,(u,v)) in enumerate(zip(pool,fees,strict=True)):
            spill = .0015*(i==0)
            f['cost_m'] = old[i]['total_m']+sum((u,v,.0005,spill))
            rows.append(dict(forecast=outputs[i].tolist(),joint_m=u,value_m=v,
                             geometry_m=.0005,spill_m=spill,total_m=f['cost_m']))
        h = dict(finalists=pool,selected=1,lateral=dict(rows=old),tandem=dict(mode='full',rows=rows))
        p = dict(horizon=h,estimated_friction=.3,estimated_mass=.2)
        picks = learn_audit.rerank(models,p,*args[:4])
        self.assertTrue(all(x['index']==1 for x in picks.values()))
        with self.assertRaises(ValueError):
            learn_audit.rerank(models,p,*args[:3],3)
        rows[1]['forecast'][2] += .01
        with self.assertRaises(AssertionError):
            learn_audit.rerank(models,p,*args[:4])

    def test_metrics(self):
        keys = [('low',0),('high',0)]
        rows = []
        for s,i,val in [('low',0,1.),('high',0,3.)]:
            preds = {k:[.25,val,2.,5.,val] for k in learn_audit.NAMES}
            rows.append(dict(split=s,case=i,predictions=preds,truth=[1.,0.,1.,4.,0.],success=True))
        metrics = learn_audit.measure(rows,keys)
        self.assertEqual(metrics['layouts'],2)
        self.assertEqual(metrics['strokes'],2)
        self.assertEqual(metrics['brier']['scores']['weights'],.75**2)
        self.assertEqual(metrics['longitudinal_mae_mm']['scores']['weights'],2.)
        self.assertEqual(metrics['lateral_mae_mm']['weights_minus_control']['ci95'],[0.,0.])
        self.assertEqual(metrics['peak_mae_mm']['scores']['weights'],1.)
        self.assertAlmostEqual(metrics['return_rmse']['scores']['weights'],np.sqrt(5.))
        with self.assertRaises(ValueError):
            learn_audit.measure(rows+rows,keys)
