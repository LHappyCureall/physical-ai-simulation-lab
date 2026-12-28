"""Action conditioning, physics-only labels and offline policy gradients."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from budget_lab.train import GAMMA
from finale_lab import value,value_data,value_train as train


def model():
    rng = np.random.default_rng(117)
    return {k:rng.normal(0.,.1,shape) for k,shape in value.SHAPES.items()}


def scene():
    state = np.zeros((11,3,13))
    state[:,0,0] = np.arange(11)*.01
    state[:,1,1] = .08
    state[:,2,1] = -.09
    return dict(state=state,observed=state[::2,:,:7].copy(),goal=np.array([.105,0.]),
                actions=np.tile([.01,0.,.03,0.,.35],(5,1)),ticks=np.arange(0,11,2))


class Terminal(TestCase):
    def test_stitched_reward_preserves_prior_neighbor_breach(self):
        from finale_lab.checkpoint import stitch
        z = scene()
        z['state'][2,1,0] = .021
        old = dict(plans=[{}]*5,actions=z['actions'].tolist())
        suffix = dict(goal=z['goal'],state=z['state'][6:],observed=z['observed'][3:],
                      ticks=z['ticks'][3:]-6,actions=z['actions'][3:])
        log = dict(plans=[{}]*2,actions=suffix['actions'].tolist())
        _,joined = stitch(log,suffix,old,z)
        for j,label in value_data.labels(joined).items():
            self.assertEqual(label[0],0.)
            np.testing.assert_allclose(label,value_data.labels(z)[j])
        with self.assertRaises(ValueError):
            stitch(log,dict(suffix,goal=z['goal']+.01),old,z)

    def test_prefer_complete_rollout_never_double_count(self):
        def audit(accepted):
            rows = [dict(split='high',case=i,source=i+6,translation_mm=2. if ok else 2.01,
                         rotation_deg=5.,eligible=ok) for i,ok in enumerate(accepted)]
            return dict(translation_mm=2.,rotation_deg=5.,rows=rows,pairs=len(rows),
                        retained=sum(accepted))
        full = audit([True,False,True,False])
        restored = audit([True,True,False,False])
        self.assertEqual(value_data.select(full,restored),{
            ('high',0):'branches',('high',1):'checkpoints',('high',2):'branches'})
        restored['rows'][1]['source'] = 22
        with self.assertRaises(ValueError):
            value_data.select(full,restored)
        restored['rows'][1]['source'] = 7
        restored['rows'][1]['rotation_deg'] = 5.01
        with self.assertRaises(ValueError):
            value_data.select(full,restored)

    def test_discount_and_pathwise_breach(self):
        z = scene()
        rows = value_data.labels(z)
        self.assertEqual(set(rows),{3,4})
        self.assertAlmostEqual(rows[4][1],1.+.18*(2./6.)-.035)
        self.assertAlmostEqual(rows[3][1],.18*(2./6.)-.035+GAMMA*rows[4][1])
        self.assertEqual(rows[3][0],1.)
        z['state'][9,1,0] = .021
        rows = value_data.labels(z)
        self.assertEqual(rows[3][0],0.)
        self.assertLess(rows[3][1],0.)
        self.assertEqual(rows[3][2],0.)

    def test_replayed_decision_uses_original_observation(self):
        z = scene()
        f = dict(feasible=True,commands=z['actions'][3:4].tolist(),path=z['observed'][4:5].tolist())
        plan = dict(estimated_friction=.3,horizon=dict(finalists=[f],selected=0))
        log = dict(plans=[{},{},{},plan,plan])
        frozen = (log,scene())
        args = log,z,('reserve','east',0),3,'swap'
        before = list(value_data.examples(*args,source=frozen))
        z['observed'][3:5,0,0] += .006
        after = list(value_data.examples(*args,source=frozen))
        np.testing.assert_array_equal(before[0].x,after[0].x)
        self.assertFalse(np.array_equal(before[1].x,after[1].x))
        z['actions'][3,1] += .002
        with self.assertRaises(ValueError):
            list(value_data.examples(*args,source=frozen))

    def test_same_endpoint_different_contact(self):
        z = scene()
        args = model(),z['observed'][3],z['observed'][0],z['goal'],2,.3
        cmd = z['actions'][:2]
        cmd[1,1] = .01
        poses = z['observed'][[4,4]]
        pred = value.predict(*args,cmd,poses)
        self.assertEqual(tuple(pred),value.OUTPUTS)
        self.assertTrue((pred['miss_mm']>=0.).all())
        self.assertTrue(((pred['success']>0.)&(pred['success']<1.)).all())
        self.assertNotEqual(*value.utility(pred))
        rev = value.predict(*args,cmd[::-1],poses[::-1])
        np.testing.assert_allclose(value.utility(pred),value.utility(rev)[::-1])
        with self.assertRaises(ValueError):
            value.predict(*args,cmd,poses[:1])
        with self.assertRaises(ValueError):
            value.predict(*args[:4],3,.3,cmd,poses)
        self.assertEqual(value.utility(value.predict(*args,[],[])).size,0)

    def test_cached_immutable_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'check.npz'
            np.savez(path,fields=value.FIELDS,outputs=value.OUTPUTS,**model())
            net = value.load(path)
            self.assertIs(net,value.load(path))
            with self.assertRaises(ValueError):
                net['b'][0] = 0.

    def test_held_out_rows_rejected(self):
        ex = value_data.Example(('reserve','west',24),3,'full',4,None,None)
        with self.assertRaises(ValueError):
            train.optimize([ex],[])
        ex.layout = 'reserve','low',22
        with self.assertRaises(ValueError):
            train.optimize([],[(ex,ex)])


class PolicyGradient(TestCase):
    def test_prefer_higher_return(self):
        p = np.array([[.5,.1,.5],[.5,.1,.5]])
        r = np.array([[.55,-.4]])
        loss,g = train.paired_loss(p,r)
        self.assertAlmostEqual(loss,-.075)
        self.assertLess(g[0,1],0.)
        self.assertGreater(g[0,2],0.)
        self.assertLess(train.paired_loss(p-.01*g,r)[0],loss)
        np.testing.assert_allclose(train.paired_loss(p,r[:,::-1])[1],-g)
        np.testing.assert_array_equal(train.paired_loss(p,r*0.)[1],0.)

    def test_combined_gradient(self):
        rng = np.random.default_rng(118)
        net = model()
        x = rng.normal(size=(10,len(value.FIELDS)))
        y = rng.uniform(size=(6,3))
        w = rng.uniform(size=6)
        r = rng.normal(size=(2,2))
        def loss():
            p = value.forward(net,x)[1]
            bce = -y[:,0]*np.log(p[:6,0])-(1.-y[:,0])*np.log(1.-p[:6,0])
            error = .5*(p[:6,1:]-y[:,1:])**2
            reg = .0003*sum((net[k]**2).sum() for k in ('w','v'))
            return (np.mean(w*(.6*bce+error@[1.,.6]))+reg+
                    train.DIRECT*train.paired_loss(p[6:],r)[0])
        g = train.gradients(net,x,y,w,r,train.DIRECT)
        for k in net:
            direction = rng.normal(size=net[k].shape)
            net[k] += 1.e-6*direction
            plus = loss()
            net[k] -= 2.e-6*direction
            minus = loss()
            net[k] += 1.e-6*direction
            self.assertAlmostEqual((plus-minus)/2.e-6,(g[k]*direction).sum(),places=7)

    def test_rollback(self):
        base = model()
        trial = {k:a.copy() for k,a in base.items()}
        trial['c'][1] = 100.
        x = np.zeros((2,len(value.FIELDS)))
        y = value.forward(base,x)[1]
        got,info = train.retain(base,trial,x,y,dict(previous=np.ones(2,bool)))
        self.assertIs(got,base)
        self.assertTrue(info['rollback'])
        self.assertEqual(info['alpha'],0.)
