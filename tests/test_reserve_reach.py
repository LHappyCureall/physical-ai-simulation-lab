"""CPU tests for remaining-budget training and inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from reserve_lab import reach,reach_data,reach_train


def scene():
    state = np.zeros((9,3,13))
    state[:,0,0] = np.arange(9)*.010
    state[:,1,1] = .080
    state[:,2,1] = -.090
    return dict(goal=np.array([.085,0.]),state=state,ticks=np.arange(0,9,2),
                actions=np.zeros((4,5)),observed=state[::2,:,:7].copy())


class Targets(TestCase):
    def test_progress_and_unsafe_prefix(self):
        z = scene()
        np.testing.assert_allclose(reach_data.targets(z,2),[1,0,20,0])
        z['state'][7,1,0] = .021
        np.testing.assert_allclose(reach_data.targets(z,2),[0,0,20,0])
        np.testing.assert_allclose(reach_data.targets(z,3),[0,0,20,1])

    def test_failed_search_has_no_command(self):
        z = scene()
        z['state'] = z['state'][:5]
        z['ticks'] = z['ticks'][:3]
        z['actions'] = z['actions'][:2]
        z['observed'] = z['observed'][:3]
        log = dict(split='low',case=0,mode='full',plans=[{},{},dict(estimated_friction=.3)])
        rows = list(reach_data.examples(log,z,('rescue','low',0),2,'full'))
        self.assertEqual(len(rows),1)
        self.assertFalse(rows[0].issued)
        self.assertFalse(rows[0].conditional)
        np.testing.assert_allclose(rows[0].y,[0,35,0,1])
        log['plans'][2].pop('estimated_friction')
        self.assertFalse(list(reach_data.examples(log,z,('rescue','low',0),2,'full')))

    def test_holdout_rejected_and_regression_rolled_back(self):
        with self.assertRaises(ValueError):
            reach_train.optimize(None,None,None,np.array(['fit','test']))
        m = dict(brier=.1,urgency_brier=.1,shortfall_mae_mm=6.,progress_mae_mm=4.)
        self.assertTrue(reach_train.keep(m,m))
        self.assertFalse(reach_train.keep(m,dict(m,progress_mae_mm=4.51)))
        self.assertFalse(reach_train.keep(m,dict(m,urgency_brier=np.nan)))

    def test_gradient(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(7,len(reach.FIELDS)))
        y = rng.uniform(size=(len(x),4))
        weight = rng.uniform(size=len(y))
        net = {k:rng.normal(0.,.1,shape) for k,shape in reach.SHAPES.items()}
        def loss():
            p = reach.forward(net,x)[1]
            terms = -(y*np.log(p.clip(.00001))+(1-y)*np.log((1-p).clip(.00001)))
            terms[:,1:3] = .5*(p[:,1:3]-y[:,1:3])**2
            return (np.mean(weight*(terms@[1.,.7,1.,.6]))
                    +.0002*sum(np.sum(net[k]**2) for k in ('w','v')))
        g = reach_train.gradients(net,x,y,weight)
        for key in net:
            direction = rng.normal(size=net[key].shape)
            net[key] += 1.e-6*direction
            plus = loss()
            net[key] -= 2.e-6*direction
            minus = loss()
            net[key] += 1.e-6*direction
            self.assertAlmostEqual(np.sum(direction*g[key]),(plus-minus)/2.e-6,places=7)


class Inference(TestCase):
    def test_frozen_outputs_and_fees(self):
        z = scene()
        net = reach.load()
        obs = z['observed']
        args = net,obs[2],obs[0],z['goal'],3,.3
        pred = reach.predict(*args)
        self.assertEqual(tuple(pred),reach.OUTPUTS)
        self.assertGreaterEqual(pred['shortfall_mm'],0.)
        for name in ('success','urgency'):
            self.assertTrue(0.<=pred[name]<=1.)
        fees,forecast = reach.score(*args,obs)
        self.assertEqual(forecast.shape,(5,4))
        self.assertTrue(np.all(abs(fees)<=reach.CAP))
        rev,y = reach.score(*args,obs[::-1])
        np.testing.assert_allclose(fees,rev[::-1],atol=1.e-12)
        np.testing.assert_allclose(forecast,y[::-1])
        self.assertEqual(reach.score(*args,obs[:1])[0][0],0.)
        self.assertEqual(reach.score(*args,[])[1].shape,(0,4))
        with self.assertRaises(ValueError):
            reach.predict(*args[:4],4,.3)
        with self.assertRaises(ValueError):
            reach.predict(*args[:5],np.nan)

    def test_reject_schema_mismatch(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'invalid.npz'
            np.savez(path,fields=reach.FIELDS,outputs=reach.OUTPUTS[::-1])
            with self.assertRaises(ValueError):
                reach.load(path)
