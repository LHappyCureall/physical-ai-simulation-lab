"""Test the lateral coordinate, exact Monte Carlo branch gradient and retention gate."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lateral_lab import learn,learn_data,train


def candidate(x,y,valid=True):
    pose = np.zeros((3,7))
    pose[0,:2] = x,y
    return dict(feasible=valid,path=[pose.tolist()],commands=[[.02,.01,.03,-.04,.4]],
                body=0,risk=.2,q=.7,sigma_mm=2.,predicted_hit_mass=.5,raw_peaks_mm=[[5.]]*5)


class LateralModel(TestCase):
    def test_reset_frame_and_return(self):
        z = dict(state=np.zeros((5,3,13)),ticks=np.array([0,2,4]),goal=np.array([0.,.10]),
                 actions=np.zeros((2,5)))
        z['state'][2,0,:2] = [-.025,.07]
        z['state'][4,0,:2] = [.002,.098]
        y = learn_data.targets(z)
        np.testing.assert_allclose(y[:,0]*learn.SCALE_MM,[25.,2.])
        self.assertGreater(y[-1,1],.95)
        z['state'][3,1,0] = .0201
        self.assertLess(learn_data.targets(z)[-1,1],0.)

    def test_solver_skip_and_feedback_time(self):
        net = {k:np.zeros(shape) for k,shape in learn.SHAPES.items()}
        state,origin = np.zeros((2,3,7))
        state[0,:2] = .06,.04
        goal = np.array([.10,0.])
        pool = [candidate(.06,.003),candidate(.03,-.027),candidate(.01,.090,False)]
        def predict(remaining,items):
            return learn.predict(net,items,state,origin,goal,remaining,.3,.2,diagnostics=True)
        for k in (4,5):
            cost,err,reward = predict(k,pool)
            np.testing.assert_array_equal(cost,0.)
            self.assertIsNone(err)
            self.assertIsNone(reward)
        for k in (1,2,3):
            cost,err,reward = predict(k,pool)
            np.testing.assert_allclose(err,[3.,27.,90.])
            np.testing.assert_allclose(cost[:,0],[-.0018,.0018,0.])
            np.testing.assert_array_equal(cost[:,1],0.)
            np.testing.assert_array_equal(reward,0.)
            np.testing.assert_allclose(cost,predict(k,pool[::-1])[0][::-1])
            np.testing.assert_array_equal(predict(k,pool[1:])[0],0.)
        self.assertEqual(predict(3,[])[0].shape,(0,2))

    def test_clipped_feasible_costs(self):
        scores = np.array([[-4.,3.],[8.,-1.],[1.,99.]])
        out = learn.costs(scores,[True,True,False])
        np.testing.assert_allclose(out,[[-.003,-.002],[.003,.002],[0.,0.]])
        np.testing.assert_array_equal(scores[0],[-4.,3.])

    def test_guard(self):
        base = dict(rmse=.4,lateral_mae_mm=2.)
        self.assertTrue(train.keep(base,base))
        self.assertFalse(train.keep(base,dict(base,rmse=.42)))
        self.assertFalse(train.keep(base,dict(base,lateral_mae_mm=2.16)))
        self.assertFalse(train.keep(base,dict(base,lateral_mae_mm=np.nan)))
        item = learn_data.Example('v92fork',('relay','east',24),3,np.zeros(2),np.zeros(2),0.)
        with self.assertRaises(ValueError):
            train.optimize([item],[(item,item)])

    def test_model_contract(self):
        with TemporaryDirectory() as t:
            path = Path(t)/'weights.npz'
            net = {k:np.zeros(shape) for k,shape in learn.SHAPES.items()}
            np.savez(path,fields=learn.FIELDS[::-1],**net)
            with self.assertRaises(ValueError):
                learn.load(path)
            net['b'][0] = np.nan
            np.savez(path,fields=learn.FIELDS,**net)
            with self.assertRaises(ValueError):
                learn.load(path)


class BranchDerivative(TestCase):
    def test_pair_equivalence(self):
        y = np.array([[.2,.1],[.3,.5],[.9,.6],[-.2,-.1],[.1,-2.],[4.,2.]])
        base = np.array([[.008,.01],[.011,.021],[.05,.032]])
        reward = np.array([[-.1,.7],[1.,.2],[.4,.8]])
        loss,g = train.paired_loss(y,base,reward)
        exact = []
        for score,cost,r in zip(y.reshape(-1,2,2),base,reward,strict=True):
            f = cost+learn.costs(score,[True,True]).sum(1)
            p = np.exp(-f/train.TEMPERATURE)
            exact.append((p/p.sum())@r)
        self.assertAlmostEqual(loss,-np.mean(exact))
        for i,j in np.ndindex(y.shape):
            h = np.zeros_like(y)
            h[i,j] = 1.e-6
            a,b = [train.paired_loss(y+s*h,base,reward)[0] for s in (1.,-1.)]
            self.assertAlmostEqual((a-b)/2.e-6,g[i,j],places=8)
        np.testing.assert_array_equal(g[4:],0.)
        self.assertEqual(g[3,0],0.)
        self.assertLess(train.paired_loss(y-.1*g,base,reward)[0],loss)

    def test_shared_network_gradient(self):
        rng = np.random.default_rng(9601)
        net = {k:rng.normal(0.,.15,size=s) for k,s in learn.SHAPES.items()}
        x = rng.normal(size=(9,len(learn.FIELDS)))
        y = rng.uniform(.1,.9,(9,2))
        cost = rng.uniform(0.,.02,(2,2))
        reward = y[5:,1].reshape(-1,2)
        d = train.gradients(net,x,y,5,cost,reward,.25)
        def loss(a):
            p = learn.forward(a,x)[1]
            e = abs(p[:5,0]-y[:5,0])
            huber = np.where(e<.2,.5*e**2,.2*(e-.1))
            penalty = .0003*sum(np.sum(a[k]**2) for k in ('w','v'))
            return (.5*np.mean((p[:5,1]-y[:5,1])**2)+1.5*huber.mean()+penalty+
                    .25*train.paired_loss(p[5:],cost,reward)[0])
        for key in net:
            direction = rng.normal(size=net[key].shape)
            values = [loss(dict(net,**{key:net[key]+sign*1.e-6*direction})) for sign in (1.,-1.)]
            self.assertAlmostEqual((values[0]-values[1])/2.e-6,float(np.sum(d[key]*direction)),places=7)
