"""V91–V92 training labels, controller terms and paired-return derivatives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from relay_lab import learn,policy_audit,train


def option(miss,valid=True):
    pose = np.zeros((3,7))
    pose[0,0] = miss
    return dict(feasible=valid,path=[pose.tolist()],commands=[[0.,0.,.06,0.,.4]],
                body=0,risk=.1,q=.6,sigma_mm=2.,predicted_hit_mass=.4,raw_peaks_mm=[[4.]]*5)


class RelayLabels(unittest.TestCase):
    def test_handoff(self):
        z = dict(state=np.zeros((11,3,13)),ticks=np.arange(0,11,2),goal=np.zeros(2))
        z['state'][8,0,0] = .010
        self.assertEqual(train.handoff(z,[],3),1.)
        z['state'][8,0,0] = .012
        self.assertEqual(train.handoff(z,[],3),0.)
        pool = [option(.016),option(.008,False)]
        plans = [{}]*4+[dict(horizon=dict(finalists=pool))]
        self.assertEqual(train.handoff(z,plans,3),0.)
        pool[1]['feasible'] = True
        self.assertEqual(train.handoff(z,plans,3),1.)
        z['state'][9,1,0] = .04
        self.assertEqual(train.handoff(z,plans,3),1.)
        z['state'][6,1,0] = .0201
        self.assertEqual(train.handoff(z,plans,3),0.)
        self.assertEqual(train.handoff(z,plans,4),0.)

    def test_holdout_and_rollbacks(self):
        self.assertEqual([train.partition(i) for i in (21,22,23,24)],['fit','retain','retain','test'])
        base = dict(rmse=.5,brier=.13)
        self.assertTrue(train.keep(base,base))
        self.assertFalse(train.keep(base,dict(rmse=.52,brier=.1)))
        self.assertFalse(train.keep(base,dict(rmse=.45,brier=.15)))
        self.assertFalse(train.keep(base,dict(rmse=.41,brier=np.nan)))
        item = train.Example('fork',('bound','east',24),3,np.zeros(2),np.zeros(2),0.)
        with self.assertRaises(ValueError):
            train.optimize([item],[(item,item)])

    def test_pair_gradient(self):
        y = np.array([[.6,.1],[.2,.5],[.7,.6],[.2,-.1],[.1,-2.],[.9,2.]])
        costs = np.array([[.008,.01],[.011,.021],[.05,.032]])
        rewards = np.array([[-.1,.7],[1.,.2],[.4,.8]])
        loss,g = train.paired_loss(y,costs,rewards)
        for i,j in np.ndindex(y.shape):
            h = np.zeros_like(y)
            h[i,j] = 1.e-6
            a,b = [train.paired_loss(y+s*h,costs,rewards)[0] for s in (1.,-1.)]
            self.assertAlmostEqual((a-b)/2.e-6,g[i,j],places=8)
        self.assertEqual(g[4,1],0.)
        self.assertGreater(g[0,1],0.)
        self.assertLess(g[1,1],0.)
        self.assertLess(train.paired_loss(y-.1*g,costs,rewards)[0],loss)

    def test_gradient_through_network(self):
        rng = np.random.default_rng(913)
        net = {k:rng.normal(0.,.15,size=s) for k,s in learn.SHAPES.items()}
        x = rng.normal(size=(9,len(learn.FIELDS)))
        x[:,0] = [1.,0.,1.,0.,0.,1.,1.,1.,1.]
        y = rng.uniform(.1,.9,(9,2))
        cost = rng.uniform(0.,.02,(2,2))
        reward = y[5:,1].reshape(-1,2)
        d = train.gradients(net,x,y,5,cost,reward,.22)
        def loss(a):
            p = learn.forward(a,x)[1]
            r = p[:5,0]
            bce = -np.sum(x[:5,0]*(y[:5,0]*np.log(r)+(1.-y[:5,0])*np.log(1.-r)))/2.
            penalty = .0003*sum(np.sum(a[k]**2) for k in ('w','v'))
            return (.5*np.mean((p[:5,1]-y[:5,1])**2)+.4*bce+penalty+
                    .22*train.paired_loss(p[5:],cost,reward)[0])
        for key in net:
            direction = rng.normal(size=net[key].shape)
            values = [loss(dict(net,**{key:net[key]+sign*1.e-6*direction})) for sign in (1.,-1.)]
            self.assertAlmostEqual((values[0]-values[1])/2.e-6,float(np.sum(d[key]*direction)),places=7)

    def test_solver_pool_is_preserved(self):
        net = learn.load()
        state = np.zeros((3,7))
        state[0,0] = .06
        state[1:,1] = [.12,-.12]
        pool = [option(.002),option(.035),option(.01,False)]
        def predict(n,items):
            return learn.predict(net,items,state,state,np.zeros(2),n,.3,.2)
        a = predict(2,pool)
        self.assertEqual(a.shape,(3,2))
        self.assertTrue((abs(a)<=np.array([.003,.004])).all())
        np.testing.assert_array_equal(a[-1],0.)
        np.testing.assert_allclose(a[:2],predict(2,pool[:2]))
        np.testing.assert_allclose(a,predict(2,pool[::-1])[::-1])
        np.testing.assert_array_equal(predict(1,pool)[:,0],0.)
        np.testing.assert_array_equal(predict(3,pool),0.)
        np.testing.assert_array_equal(predict(2,pool[1:]),0.)
        self.assertEqual(predict(1,[]).shape,(0,2))

    def test_bad_inputs(self):
        net = learn.load()
        with TemporaryDirectory() as t:
            f = Path(t)/'weights.npz'
            np.savez(f,fields=learn.FIELDS[::-1],**net)
            with self.assertRaises(ValueError):
                learn.load(f)
            net['c'][0] = np.nan
            np.savez(f,fields=learn.FIELDS,**net)
            with self.assertRaises(ValueError):
                learn.load(f)
        pose = np.zeros((3,7))
        with self.assertRaises(ValueError):
            learn.features([option(np.nan)],pose,pose,np.zeros(2),2,.3,.2)


class AuditTests(unittest.TestCase):
    def test_sensitivity(self):
        models,_ = policy_audit.load()
        state = np.zeros((3,7))
        state[0,0] = .074
        state[1:,1] = [.09,-.12]
        goal = np.zeros(2)
        pool = [option(.002),option(.035),option(.01,False)]
        terms = learn.predict(models['weights'],pool,state,state,goal,2,.34,.25)
        rows = []
        for j,(f,(h,u)) in enumerate(zip(pool,terms,strict=True)):
            base = [.004,.018,-.02][j]
            f.update(base_cost_m=base,cost_m=base+h+u)
            rows.append(dict(risk_m=0.,world_m=0.,handoff_m=h,learn_m=u))
        horizon = dict(finalists=pool,selected=0,relay=dict(mode='full',rows=rows))
        p = dict(horizon=horizon,estimated_friction=.34,estimated_mass=.25)
        picks = policy_audit.rerank(models,p,state,state,goal,2)
        self.assertTrue(all(v['index']==0 for v in picks.values()))
        rows[0]['handoff_m'] += .0001
        with self.assertRaises(AssertionError):
            policy_audit.rerank(models,p,state,state,goal,2)

    def test_cluster_errors(self):
        rows = []
        for i in range(2):
            for j in (4,5):
                scores = dict(seed=[.6,.7],control=[.5,.4],weights=[.6,.7])
                rows.append(dict(push=j,split='low',case=i,truth=[1. if j==4 else None,.5],
                                 predictions=scores))
        report = policy_audit.measure(rows,[('low',i) for i in range(3)])
        self.assertEqual(report['strokes'],4)
        self.assertEqual(report['handoff_brier']['n'],2)
        self.assertEqual(report['return_rmse']['weights_minus_seed']['ci95'],[0.,0.])
        self.assertAlmostEqual(report['handoff_brier']['weights_minus_control']['estimate'],-.09)
        with self.assertRaises(ValueError):
            policy_audit.measure(rows,[('low',0),('low',0)])
