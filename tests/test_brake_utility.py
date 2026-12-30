"""V143 constrained return, finite tails, matched groups and online fallback."""
import json
import unittest
import numpy as np

from phase_lab import safe
from brake_lab import utility as u,utility_fit as fit,utility_data as data


def state():
    old = np.array([[.41,0.,.116,0.,0.,0.,1.],[.55,.07,.116,0.,0.,0.,1.],
                    [.60,-.07,.116,0.,0.,0.,1.]])
    obs = old.copy()
    obs[0,0] += .052
    path = obs.copy()
    path[0,0] += .07
    cmd = [.380,0.,.485,.005,.45]
    history = [(old,cmd,obs,.18)]
    candidates = [dict(body=0,commands=[cmd],path=[path.tolist()]),
                  dict(body=1,commands=[cmd],path=[path.tolist()])]
    return obs,old,np.array([.575,.01]),4,.33,.27,history,candidates


def network():
    return dict(prior=safe.load(),weights=np.zeros((25,len(u.GAIN))),bias=np.zeros(len(u.GAIN)),
                mean=np.zeros(25),scale=np.ones(25),policy=np.full(u.N_FORK,.1))


class Utility(unittest.TestCase):
    def test_tail_splits_last_atom_and_respects_order(self):
        mass = np.array([[.3,.1,.6],[.8,0.,.2]])
        support = np.array([1.,-2.,0.])
        # Worst quarter consists of .1 at -2 plus .15 at zero in the first row.
        np.testing.assert_allclose(u.lower_tail(mass,support),[-.8,.2])
        np.testing.assert_allclose(u.lower_tail(mass,support,1.),mass@support)

    def test_distribution_preserves_continuous_mean_and_binary_cost(self):
        y = np.array([data.returns(0.,20.,1),data.returns(12.,19.,4),
                      data.returns(50.,23.,2),data.returns(5.,21.,3)])
        p = fit.labels(y)
        np.testing.assert_allclose(p@u.GAIN,y[:,0])
        np.testing.assert_allclose(p@u.COST,y[:,1])
        self.assertTrue((p>=0.).all())
        self.assertRaises(ValueError,fit.labels,np.array([[.9,1.]]))

    def test_second_push_actor_has_no_forecast_leak(self):
        args = state()
        x = safe.features(*args)
        pre = u.fork_features(x)
        args[-1][0]['path'][0][0][0] += .1
        np.testing.assert_allclose(u.fork_features(safe.features(*args)),pre)
        args[-1][0]['commands'][0][2] -= .01
        self.assertFalse(np.allclose(pre,u.fork_features(safe.features(*args))))

    def test_tail_regularized_policy_gradient(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(9,3,7))
        y = rng.normal(size=(9,3))
        w = rng.normal(size=7)
        value,grad = fit.objective(w,x,y)
        for i,dirn in enumerate(np.eye(len(w))):
            diff = (fit.objective(w+1.e-5*dirn,x,y)[0]-fit.objective(w-1.e-5*dirn,x,y)[0])/(2.e-5)
            self.assertAlmostEqual(grad[i],diff,places=7)
        self.assertGreater(fit.objective(w+.01*grad,x,y)[0],value)

    def test_prior_fallback_and_bounded_charges(self):
        net = network()
        args = state()
        result = u.predict(net,*args)
        previous = safe.predict(net['prior'],*args)
        self.assertTrue(result[0]['fork'])
        self.assertFalse(result[1]['fork'])
        for q,p in zip(result,previous,strict=True):
            self.assertEqual(q['prior'],p)
            self.assertEqual(u.charge(q,disable=True),safe.charge(p))
            self.assertTrue(-.006<=u.charge(q)<=.010)
            self.assertLessEqual(q['cvar'],q['expected'])
        self.assertEqual(u.charge(result[1]),safe.charge(previous[1]))
        self.assertEqual(u.predict(net,*args[:-1],[]),[])
        self.assertRaises(ValueError,u.charge,dict(result[0],prob=2.))
        json.dumps(result,allow_nan=False)

    def test_actor_inactive_after_second_push(self):
        args = state()
        obs,old,goal,_,mu,mass,history,pool = args
        result = u.predict(network(),obs,old,goal,3,mu,mass,history*2,pool)
        self.assertTrue(all(not q['fork'] and q['preference']==0. for q in result))

    def test_retention_is_conjunctive(self):
        scores = dict(v138=dict(mse=.6,brier=.08),v143=dict(mse=.62,brier=.083))
        stats = dict(count=4,passes=1,breaches=1)
        held = dict(center=stats,v143=stats)
        self.assertTrue(fit.retention(scores,held))
        for change in (dict(count=3),dict(passes=0),dict(breaches=2)):
            self.assertFalse(fit.retention(scores,dict(held,v143=dict(stats,**change))))
        self.assertFalse(fit.retention(dict(scores,v143=dict(mse=.62,brier=.1)),held))
        self.assertFalse(fit.retention(dict(scores,v143=dict(mse=.75,brier=.083)),held))
