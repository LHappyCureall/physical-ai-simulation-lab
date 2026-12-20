"""Check V63 return learning, reachability and the boundary around retention data."""
from copy import deepcopy
import unittest

import numpy as np

from clearance_lab import branch, learn, train


def scene():
    obs = np.zeros((3, 7))
    obs[:, 6] = 1.
    obs[1, 1], obs[2, 1] = .075, -.070
    goal = np.array([.055,.005])
    pool = []
    for mm in (30,50):
        path = obs.copy()
        path[0, 0] += .001*mm
        pool.append(dict(commands=[[-.02,0.,.001*mm,0.,.45]],path=[path.tolist()],
                         body=0,peak_mm=10.,raw_peaks_mm=[[7.]]*5,q=.4,risk=.05,
                         predicted_hit_mass=.25,feasible=True))
    return obs,goal,pool


class TestClearanceLearning(unittest.TestCase):
    def test_three_heads_depend_only_on_pre_action_features(self):
        net = learn.load(train.DEST/'seed')
        obs,goal,pool = scene()
        def score(data, remaining=2):
            return learn.infer(net,obs,obs,goal,remaining,data)
        scores = score(pool)
        self.assertEqual(scores.shape,(2,3))
        self.assertEqual(score([]).shape,(0,3))
        self.assertFalse(net['c'].flags.writeable)
        self.assertTrue(np.all((scores[:,2]>0.)&(scores[:,2]<1.)))
        self.assertFalse(np.allclose(scores[:,2],score(pool,1)[:,2]))
        future = deepcopy(pool)
        for row in future:
            row.update(reach=0.,success=True,final_mm=4.,cost_m=0.,value=.5,logit=-.2)
        np.testing.assert_allclose(score(future[::-1]),scores[::-1])

    def test_reach_gradient_matches_bernoulli_loss_and_leaves_policy_unchanged(self):
        obs,goal,pool = scene()
        x = learn.features(obs,obs,goal,2,pool)
        rows = [train.Decision(x,i,t,np.empty(0),'trial',3,ok)
                for i,t,ok in [(0,-.5,False),(1,.5,True)]]
        net = train.initialize()
        initial = train.prior.gradient(net,net,rows,[])
        update = train.gradient(net,net,rows,[])
        np.testing.assert_array_equal(initial['v'][:,:2],update['v'][:,:2])
        def bce():
            pred = learn.predict(net,x)[:,2]
            return -.25*(np.log(1.-pred[0])+np.log(pred[1]))
        for key,index in [('w',(1,4)),('b',4),('v',(4,2)),('c',2)]:
            eps = 1.e-6
            start = net[key][index]
            net[key][index] = start+eps
            plus = bce()
            net[key][index] = start-eps
            minus = bce()
            net[key][index] = start
            self.assertAlmostEqual((plus-minus)/(2.*eps),update[key][index]-initial[key][index],8)

    def test_rollback_and_nonfinite_metrics(self):
        old = {k:.1 for k in train.LIMITS}
        for key,slack in train.LIMITS.items():
            current = dict(old)
            current[key] += slack
            self.assertEqual(train.rollback(old,current),[])
            current[key] += .000001
            self.assertEqual(train.rollback(old,current),[key])
        with self.assertRaises(ValueError):
            train.rollback(old,dict(old,late_brier=np.nan))

    def test_sources_are_distinct_from_all_evaluation_blocks(self):
        seed = train.read(train.DEST/'seed/training.json')
        self.assertEqual(seed['replay'],1044)
        self.assertEqual(seed['deployed']['rows'],208)
        self.assertEqual(seed['preferences']['pairs'],11)
        self.assertEqual(len(seed['inputs']),428+22)
        self.assertFalse(any(key.startswith('clearance/') for key in seed['inputs']))
        self.assertTrue(all(i<train.ARCHIVE['budget'][1]
                            for cases in branch.DESIGN.values() for i,_ in cases))
        for stage in ('seed','qualify','paired','ablate'):
            with self.assertRaises(ValueError):
                train.exploration(stage,{})

    def test_branch_pairs_reuse_the_parent_decision_frame(self):
        subset = []
        for split, interventions in branch.DESIGN.items():
            for i,push in interventions:
                trial,success,_ = train.prior.read_trial(branch.source(split,i),{})
                self.assertFalse(success)
                subset.append(train.label(trial[push-2],False))
        pairs,details = train.branches({},subset)
        self.assertEqual(len(pairs),16)
        for (a,b),entry in zip(pairs,details,strict=True):
            self.assertIs(a.x,b.x)
            self.assertNotEqual(a.selected,b.selected)
            self.assertEqual(a.stroke,b.stroke)
            self.assertEqual(a.success,entry['factual']['success'])
            self.assertEqual(b.success,entry['alternative']['success'])
            self.assertTrue(np.isfinite([a.target,b.target]).all())


if __name__=='__main__':
    unittest.main()
