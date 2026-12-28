"""CPU checks for V105 feasibility, conservative values and V107 distillation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from reach_lab import contact
from vector_lab import train as previous
from vector_lab.learn_data import Sample
from anchor_lab import learn,learn_support,learn_critic,train,learn_audit


class Anchor(TestCase):
    def test_calibration_excludes_holdout(self):
        rng = np.random.default_rng(105)
        rows = [(('vector','low',i),rng.normal(size=len(learn.SUPPORT)),i%3>0) for i in range(27)]
        net,r = learn_support.train(rows)
        held = [(k,x,not y if k[-1]>=22 else y) for k,x,y in rows]
        other,_ = learn_support.train(held)
        for k in net:
            np.testing.assert_array_equal(net[k],other[k])
        self.assertEqual(r['held_out']['n'],5)
        self.assertEqual(r['crossfit']['n'],22)
        self.assertTrue(0.<learn.threshold(net)<1.)
        self.assertTrue(0.<learn.probability(net,rows[2][1])<1.)

    def test_support_and_sampler_schema(self):
        state = np.zeros((3,7))
        state[:,6] = 1.
        state[:,:2] = [[.42,.0],[.575,.06],[.56,-.082]]
        origin = state.copy()
        origin[0,0] -= .028
        goal = np.array([.52,0.])
        tiles = [np.array([[-.01,0.],[.01,0.]])]*3
        args = state,origin,goal,contact.frame(state,tiles),.32
        self.assertEqual(learn.features(*args).shape,(len(learn.SUPPORT),))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'net.npz'
            net = {**previous.initial(),**{k:np.zeros(s) for k,s in learn.EXTRA.items()}}
            net['calibration'][0] = 1.
            net['cutoff'][0] = .62
            data = dict(**net,fields=learn.FIELDS,sd=learn.SD,support=learn.SUPPORT)
            np.savez(path,**data)
            loaded = learn.load(path)
            self.assertAlmostEqual(learn.support(loaded,*args),.5)
            self.assertAlmostEqual(learn.threshold(loaded),.62)
            np.testing.assert_array_equal(learn.propose(loaded,*args)[0],learn.propose(net,*args)[0])
            net['cutoff'][0] = 0.
            np.savez(path,**data)
            with self.assertRaises(ValueError):
                learn.load(path)

    def test_conservative_curvature(self):
        rng = np.random.default_rng(108)
        probes = rng.normal(size=(4,5,6))
        w,q = rng.normal(size=(2,6))
        _,gradient,hessian = learn_critic.conservative(probes,w)
        a,b = [learn_critic.conservative(probes,w+i*1.e-6*q) for i in (1,-1)]
        self.assertAlmostEqual(gradient@q,(a[0]-b[0])/2.e-6,places=6)
        np.testing.assert_allclose(hessian@q,(a[1]-b[1])/2.e-6,atol=1.e-8)
        self.assertGreaterEqual(np.linalg.eigvalsh(hessian).min(),-1.e-10)
        x,y = rng.normal(size=(6,len(learn.FIELDS))),rng.normal(size=(6,4))
        z = learn.basis(x,y)
        d = learn_critic.differences(x,y,z)
        self.assertEqual(z.shape,(6,learn.QDIM))
        np.testing.assert_array_equal(d[:,0],0.)
        net = dict(critic=np.zeros(learn.QDIM),covariance=np.eye(learn.QDIM))
        lower,mean,uncertainty = learn.value(net,x,y)
        self.assertTrue((lower<mean).all())
        self.assertTrue((uncertainty>0.).all())

    def test_counterfactual_exclusions(self):
        rng = np.random.default_rng(111)
        rows = [Sample(('vector','east',i),'v105',rng.normal(size=len(learn.FIELDS)),
                       rng.normal(size=4),float(rng.normal()),False) for i in range(17)]
        a = rows[0]
        b = Sample(a.layout,'v105',a.x,rng.normal(size=4),.6,True)
        rows.append(b)
        probs,before = learn_critic.targets(rows,[(a,b)])
        a.reward += 4.
        rows[5].reward += 4.
        changed,after = learn_critic.targets(rows,[(a,b)])
        self.assertEqual(before['pessimistic_gap'],after['pessimistic_gap'])
        self.assertLess(changed[0],probs[0])
        with self.assertRaises(ValueError):
            learn_critic.targets(rows,[(a,rows[1])])

    def test_support_missing_on_fallback(self):
        item = dict(generated=16,neighbor=1,selected=None,seed={},control={},executed=True,
                    support=.42,low=True,fallback=True,feasible=None,prediction=.05,reward=.25)
        rows = [item,{**item,'low':False,'support':.7,'fallback':False,'feasible':True}]
        report = learn_audit.summarize(rows,.61)
        self.assertEqual(report['support']['accepted'],1)
        self.assertEqual(report['support']['feasible_when_accepted'],1)
        self.assertEqual(report['support']['fallback'],1)
        self.assertAlmostEqual(report['critic']['rmse'],.20)

    def test_gradient_matches_policy_objective(self):
        rng = np.random.default_rng(107)
        net = previous.initial()
        anchor = {k:v+.01*rng.normal(size=v.shape) for k,v in net.items()}
        x = rng.normal(size=(10,len(learn.FIELDS)))
        y = np.column_stack((rng.integers(0,2,size=10),rng.normal(size=(10,3))))
        r = rng.normal(size=10)
        teacher = np.array([.2,.7])
        weights = np.exp(.55*r[:6])
        def objective(model,direct):
            policy = learn.forward(model,x)[1:]
            ll = learn.density(*policy,y)[0]
            return (-ll[:6]@weights/weights.sum()
                    +direct*train.PG*previous.policy_loss(ll[6:],r[6:])[0]
                    +direct*train.DISTILL*train.preference(ll[6:],teacher)[0]
                    +train.TRUST*previous.divergence(learn.forward(anchor,x)[1:],policy)[0]
                    +.00025*sum(np.sum(model[k]**2) for k in ('w','v')))
        for direct in (False,True):
            g = train.gradients(net,x,y,r,6,anchor,teacher,direct)
            for k in net:
                a = rng.normal(size=net[k].shape)
                def f(sign):
                    return objective({**net,k:net[k]+a*sign*1.e-6},direct)
                self.assertAlmostEqual((f(1)-f(-1))/2.e-6,np.sum(g[k]*a),places=6)
        _,d = train.preference(np.zeros(4),teacher)
        self.assertTrue(d[1]>0. and d[3]<0.)
