"""Tests for checkpoint swaps and layout-cluster uncertainty."""
from unittest import TestCase

import numpy as np

from lateral_lab import learn,learn_audit


def option(y):
    pose = np.zeros((3,7))
    pose[0,:2] = [.09,y]
    return dict(feasible=True,path=[pose.tolist()],commands=[[.01,0.,.06,y,.4]],base_cost_m=.01,
                body=0,risk=.2,q=.6,sigma_mm=3.,predicted_hit_mass=.7,raw_peaks_mm=[[4.]]*5)


class Checkpoints(TestCase):
    def test_rank_uses_world_and_feasibility(self):
        models = {name:{k:np.zeros(shape) for k,shape in learn.SHAPES.items()}
                  for name in learn_audit.NAMES}
        state,origin = np.zeros((2,3,7))
        state[0,:2] = .06,.025
        goal = np.array([.10,0.])
        pool = [option(.003),option(.017),option(.05)]
        pool[2].update(feasible=False,base_cost_m=-1.)
        args = (state,origin,goal,3,.3,.2)
        fees,mm,values = learn.predict(models['weights'],pool,*args,diagnostics=True)
        rows = []
        for i,(f,(u,v)) in enumerate(zip(pool,fees,strict=True)):
            world = -.0005*(i==1)
            f['cost_m'] = f['base_cost_m']+sum((u,world,v))
            rows.append(dict(lateral_mm=mm[i],return_value=values[i],lateral_m=u,learn_m=v,world_m=world))
        h = dict(finalists=pool,selected=0,lateral=dict(mode='full',rows=rows))
        p = dict(horizon=h,estimated_friction=.3,estimated_mass=.2)
        picks = learn_audit.rerank(models,p,*args[:4])
        self.assertEqual(picks['weights']['index'],0)
        self.assertEqual(picks['off']['index'],1)
        rows[1]['lateral_mm'] += .01
        with self.assertRaises(AssertionError):
            learn_audit.rerank(models,p,*args[:4])

    def test_means_and_repeated_strokes(self):
        keys = [('low',0),('high',0)]
        rows = []
        for s,i,val in [('low',0,1.),('low',0,2.),('high',0,3.)]:
            preds = {k:[val,val] for k in learn_audit.NAMES}
            preds['solver'] = [0.,None]
            rows.append(dict(split=s,case=i,predictions=preds,truth=[0.,0.]))
        metrics = learn_audit.measure(rows,keys)
        self.assertEqual(metrics['layouts'],2)
        self.assertEqual(metrics['strokes'],3)
        self.assertEqual(metrics['lateral_mae_mm']['weights_minus_solver']['ci95'],[2.,2.])
        self.assertAlmostEqual(metrics['return_rmse']['scores']['weights'],np.sqrt(14./3.))
        with self.assertRaises(ValueError):
            learn_audit.measure(rows,keys+keys)
        with self.assertRaises(ValueError):
            learn_audit.measure([],keys)
