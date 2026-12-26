"""Direct branch learning, future costs and retention checks for the second push."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from tandem_lab import learn,learn_data,train


def candidate(x,y,valid=True):
    pose = np.zeros((3,7))
    pose[0,:2] = x,y
    pose[1:,:2] = [[.07,-.1],[.04,.09]]
    return dict(feasible=valid,path=[pose.tolist()],commands=[[.02,.01,.03,-.04,.4]],
                body=0,risk=.2,q=.7,sigma_mm=2.,predicted_hit_mass=.5,raw_peaks_mm=[[5.]]*5)


class Controllability(TestCase):
    def test_terminal_geometry_and_breach(self):
        z = dict(state=np.zeros((7,3,13)),ticks=np.array([0,2,4,6]),goal=np.array([.06,.08]),
                 actions=np.zeros((3,5)))
        z['state'][4,0,:2] = [.04,.07]
        z['state'][6,0,:2] = [.06,.09]
        z['state'][5,2,1] = -.018
        y = learn_data.targets(z)
        np.testing.assert_allclose(y[:4],[1.,8.,6.,18.])
        r = learn_data.returns(z['state'],z['ticks'],z['goal'])[0]
        self.assertAlmostEqual(y[4],r[1]-.94*(.08*.4+.10*.3+.08*.9))
        z['state'][1,1,0] = .0201
        failed = learn_data.targets(z)
        self.assertEqual(failed[0],0.)
        self.assertAlmostEqual(failed[3],20.1)
        self.assertLess(failed[4],0.)
        z['actions'] = z['actions'][:1]
        with self.assertRaises(ValueError):
            learn_data.targets(z)

    def test_second_only(self):
        rng = np.random.default_rng(917)
        net = {k:rng.normal(0.,.1,size=shape) for k,shape in learn.SHAPES.items()}
        origin,state = np.zeros((2,3,7))
        state[0,:2] = .035,.06
        pool = [candidate(.06,.03),candidate(.12,.01),candidate(.09,.002,False)]
        def call(items,n):
            return learn.predict(net,items,state,origin,np.array([.13,0.]),n,.3,.2,diagnostics=True)
        for n in (1,2,3,5):
            zero,forecasts = call(pool,n)
            np.testing.assert_array_equal(zero,0.)
            self.assertIsNone(forecasts)
        fees,p = call(pool,4)
        self.assertEqual(p.shape,(3,5))
        self.assertTrue(np.all((p[:,0]>0.) & (p[:,0]<1.)))
        self.assertTrue(np.all(p[:,1:4]>0.))
        np.testing.assert_allclose(fees,call(pool[::-1],4)[0][::-1])
        np.testing.assert_array_equal(fees[-1],0.)
        np.testing.assert_array_equal(call(pool[1:],4)[0],0.)
        np.testing.assert_allclose(fees[:2],call(pool[:2],4)[0])

    def test_monotonicity_and_clipping(self):
        good = np.array([.9,.1,.1,.3,.9])
        bad = np.array([.05,6.,12.,5.,-3.])
        out = learn.costs(np.array([good,bad,good]),[True,True,False])
        np.testing.assert_allclose(out,[[-.003,-.002],[.003,.002],[0.,0.]])
        for j in range(4):
            x = good.copy()
            x[j] += -.1 if j==0 else .1
            fees = learn.costs(np.array([good,x]),[True,True])
            self.assertGreater(fees[1,0],fees[0,0])

    def test_guard_and_schema(self):
        base = dict(brier=.18,rmse=.7,geometry_mae_mm=[6.,4.,4.])
        self.assertTrue(train.keep(base,base))
        for trial in [dict(brier=.192),dict(rmse=.72),dict(geometry_mae_mm=[6.,4.,4.41]),
                      dict(geometry_mae_mm=[6.,np.nan,4.])]:
            self.assertFalse(train.keep(base,dict(base,**trial)))
        item = learn_data.Example('v97',('lateral','west',22),1,np.zeros(2),np.zeros(5),0.)
        with self.assertRaises(ValueError):
            train.optimize([item],[(item,item)])
        with TemporaryDirectory() as t:
            path = Path(t)/'weights.npz'
            net = {k:np.zeros(shape) for k,shape in learn.SHAPES.items()}
            np.savez(path,fields=learn.FIELDS,outputs=learn.OUTPUTS[::-1],**net)
            with self.assertRaises(ValueError):
                learn.load(path)


class PolicyGradient(TestCase):
    def test_exact_expectation(self):
        y = np.array([[.2,.1,.2,.3,.5],[.8,.1,.2,.2,.9],[.65,0.,0.,0.,2.],[.1,6.,6.,6.,-2.]])
        cost = np.array([[.008,.01],[.011,.021]])
        r = np.array([[-.2,.9],[.8,.1]])
        loss,g = train.paired_loss(y,cost,r)
        expected = []
        for ab,base,reward in zip(y.reshape(-1,2,5),cost,r,strict=True):
            total = base+learn.costs(ab,[True,True]).sum(1)
            p = np.exp(-total/train.TEMPERATURE)
            expected.append((p/p.sum())@reward)
        self.assertAlmostEqual(loss,-np.mean(expected))
        for i,j in np.ndindex(y.shape):
            h = np.zeros_like(y)
            h[i,j] = 1.e-6
            a,b = [train.paired_loss(y+s*h,cost,r)[0] for s in (1.,-1.)]
            self.assertAlmostEqual((a-b)/2.e-6,g[i,j],places=8)
        np.testing.assert_array_equal(g[2:],0.)
        self.assertLess(train.paired_loss(y-.1*g,cost,r)[0],loss)

    def test_joint_network_gradient(self):
        rng = np.random.default_rng(1001)
        net = {k:rng.normal(0.,.15,size=s) for k,s in learn.SHAPES.items()}
        x = rng.normal(size=(9,len(learn.FIELDS)))
        y = rng.uniform(.1,.9,(9,5))
        y[:,0] = y[:,0]>.5
        cost = rng.uniform(0.,.02,(2,2))
        reward = y[5:,4].reshape(-1,2)
        d = train.gradients(net,x,y,5,cost,reward,train.DIRECT)
        def loss(a):
            p = learn.forward(a,x)[1]
            e = abs(p[:5,1:4]-y[:5,1:4])
            huber = np.where(e<.5,.5*e**2,.5*(e-.25))
            ce = -np.where(y[:5,0]>0,np.log(p[:5,0]),np.log(1.-p[:5,0]))
            penalty = .0004*sum(np.sum(a[k]**2) for k in ('w','v'))
            return (.5*np.mean((p[:5,4]-y[:5,4])**2)+.6*huber.sum(1).mean()+penalty+
                    .45*ce.mean()+train.DIRECT*train.paired_loss(p[5:],cost,reward)[0])
        for key in net:
            direction = rng.normal(size=net[key].shape)
            values = [loss(dict(net,**{key:net[key]+sign*1.e-6*direction})) for sign in (1.,-1.)]
            self.assertAlmostEqual((values[0]-values[1])/2.e-6,float(np.sum(d[key]*direction)),places=7)
