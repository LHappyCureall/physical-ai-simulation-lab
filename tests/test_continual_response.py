"""Deployment and numerical checks for V51 and V52."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from continual_lab import experience,planner,response,robot,train


class LearningTests(TestCase):
    def test_fresh_test_layouts(self):
        evidence = robot.independence()
        self.assertEqual(evidence['v52'],108+8)
        self.assertEqual(evidence['v50'],24)
        self.assertEqual(len(robot.protocol('paired')[2]('low')),54)
        self.assertEqual(len(robot.protocol('paired')[2]('high')),54)

    def test_context_disjoint_from_final(self):
        roles = {}
        for name,p in experience.inventory():
            self.assertFalse(p.is_relative_to(robot.ROOT/'ablate'))
            self.assertFalse(p.is_relative_to(robot.ROOT/'paired'))
            self.assertNotIn(p,roles)
            roles[p] = name
        self.assertEqual(list(roles.values()).count('archive'),168)
        self.assertEqual(list(roles.values()).count('retention'),40)
        self.assertEqual(list(roles.values()).count('validation'),8)

    def test_event_windows(self):
        j = np.zeros((7,3,3))
        j[:,1,2] = .1
        self.assertEqual(response.events(j),0)
        j[:4,0,1] = .02
        self.assertEqual(response.events(j),1)
        j[6,0,1] = .12
        self.assertEqual(response.events(j),2)
        j[6,0,1] = 0.
        j[0,0,2] = .03
        self.assertEqual(response.events(j),2)
        j[1,0,1] = np.nan
        with self.assertRaises(ValueError):
            response.events(j)

    def test_gradient_of_mixture_and_classifier(self):
        rng = np.random.default_rng(171)
        net = train.initialize()
        x = rng.standard_normal((6,response.N_IN))
        y = rng.standard_normal((6,3))*response.SCALE
        labels = np.array([0,1,2,2,2,1])
        def loss():
            _,p,heads = response.forward(net,x)
            r = abs((p[:,:,None]*heads).sum(1)-y/response.SCALE)
            huber = np.where(r>1.,r-.5,.5*r*r)
            return (huber.sum()/len(x)-.35*np.log(p[np.arange(len(x)),labels]).mean()
                    +.001*((net['w']**2).sum()+(net['v']**2).sum()))
        grads = train.gradient(net,x,y,labels)
        for k in net:
            v = rng.standard_normal(net[k].shape)
            d = net[k].copy()
            net[k] = d+1.e-6*v
            plus = loss()
            net[k] = d-1.e-6*v
            minus = loss()
            net[k] = d
            self.assertAlmostEqual((plus-minus)/2.e-6,(grads[k]*v).sum(),places=6)

    def test_stability_guard(self):
        old = dict(mm=4.,deg=6.,brier=.28)
        better = dict(old,deg=5.)
        self.assertEqual(train.gate(old,old,old,old,better),[])
        bad = dict(old,mm=4.13)
        self.assertIn('archive_mm',train.gate(old,bad,old,old,better))
        self.assertIn('deployed_brier',train.gate(old,dict(old,brier=.34),old,old,better))
        self.assertIn('validation_loss',train.gate(old,old,old,old,dict(old,mm=np.nan)))
        self.assertIn('validation_loss',train.gate(old,old,old,old,bad))

    def test_rollback_preserves_previous_parameters(self):
        count = len(train.STREAM)+2
        data = dict(role=np.array([*train.STREAM,'validation','retention']),
                    x=np.ones((count,response.N_IN)),y=np.zeros((count,3)),
                    event=np.ones(count,dtype=int))
        with patch.object(train,'gate',return_value=['archive_deg']):
            weights,log = train.fit(data,True)
        expected,_ = train.update(train.initialize(),data,np.array([0]),[],0)
        for k in expected:
            np.testing.assert_array_equal(weights[k],expected[k])
        self.assertTrue(all(r['rollback'] for r in log[1:]))
        self.assertEqual(log[-1]['replay'],4)

    def test_rotate_future_displacements_and_hold_neighbors(self):
        x = np.zeros((2,3,7))
        x[:,:,6] = 1.
        x[1,0,0] = .1
        y = planner.trajectory(x,[.001,.002,np.pi*.5])
        np.testing.assert_allclose(y[:,0,:2],[[.001,.002],[.001,.102]],atol=1.e-10)
        np.testing.assert_allclose(y[:,1:],x[:,1:])
        np.testing.assert_allclose(response.yaw(y[:,0]),np.pi*.5)

    def test_variant_effects(self):
        net = dict(train.initialize(),prior=np.array([.2,.3,.5]))
        x = np.ones((2,response.N_IN))
        b = np.tile(np.eye(2),(2,1,1))
        prob,full = response.predict(net,x,b,'full')
        p,d = response.predict(net,x,b,'norotation')
        np.testing.assert_allclose(prob,p)
        np.testing.assert_allclose(d[:,:2],full[:,:2])
        self.assertTrue(np.all(d[:,2]==0.))
        self.assertFalse(np.all(full[:,2]==0.))
        p,_ = response.predict(net,x,b,'noevent')
        np.testing.assert_allclose(p,np.tile(net['prior'],(2,1)))
        self.assertFalse(np.allclose(p,prob))

    def test_reselection_tracks_the_executed_body(self):
        start = np.zeros((3,7))
        start[:,6] = 1.
        start[1,1] = .05
        goal = np.array([.060,0.])
        def item(body,cost,safe=True):
            p = start.copy()
            p[0,0] = .01
            return dict(commands=[[0.,body*.004,.06,body*.004,.44]],path=[p.tolist()],
                        peak_mm=0. if safe else 40.,sigma_mm=0.,feasible=safe,
                        cost_m=cost,body=body,q=.2,risk=.01)
        for body in (0,1):
            finalists = [item(body,.002),item(1-body,.0021),item(0,-1.,False)]
            h = dict(selected=0,finalists=finalists)
            plan = dict(horizon=h,estimated_friction=.3,estimated_mass=.2)
            cache = dict(target_steps=[0] if body else [0,1],moves=body,continual=dict(full={}))
            def predict(net,x,basis,mode):
                correction = np.zeros((len(x),3))
                correction[:,0] = .004 if body else -.004
                return np.tile([1.,0.,0.],(len(x),1)),correction
            with patch.object(response,'predict',side_effect=predict):
                planner.rerank(plan,start,goal,2,cache,'full',[(None,None,None,.08)])
            self.assertEqual(h['selected'],1)
            self.assertTrue(h['learning']['changed'])
            self.assertEqual(cache['moves'],1-body)
            self.assertEqual(cache['target_steps'],[0,1] if body else [0])
            self.assertEqual(plan['predicted'],finalists[1]['path'])
            self.assertEqual(finalists[1]['base_cost_m'],.0021)
