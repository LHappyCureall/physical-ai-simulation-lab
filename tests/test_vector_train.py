"""CPU tests for conditional rays, paired returns, analytic gradients and retention."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from reach_lab import contact
from sequence_lab.actions import focus
from vector_lab import learn,learn_audit,train
from vector_lab.learn_data import Sample


def situation():
    state = np.zeros((3,7))
    state[:,6] = 1.
    state[:,:2] = [[.42,0],[.575,.06],[.56,-.082]]
    origin = state.copy()
    origin[0,0] -= .028
    goal = np.array([.52,0.])
    tiles = [np.array([[-.01,0.],[.01,0.]])]*3
    return state,origin,goal,contact.frame(state,tiles),.33


class ContactPolicy(TestCase):
    def test_contact_and_repeatability(self):
        context = situation()
        net = train.initial()
        geometry = context[3]
        moves,bodies = learn.propose(net,*context,limit=16)
        self.assertEqual(moves.shape,(16,5))
        self.assertEqual(set(bodies),{0,1})
        self.assertEqual(len(set(map(tuple,moves))),len(moves))
        for i in set(bodies):
            self.assertTrue(contact.screen(focus(geometry,i),moves[bodies==i]).all())
        for actual,expected in zip(learn.propose(net,*context,limit=7),(moves[:7],bodies[:7])):
            np.testing.assert_array_equal(actual,expected)
        self.assertFalse(learn.propose(net,*context,allow_neighbor=False)[1].any())
        lp = learn.logp(net,*context,moves,bodies)
        self.assertEqual(lp.shape,(16,))
        self.assertTrue(np.isfinite(lp).all())
        net['c'].reshape(-1,4)[4:,0] += 5.
        self.assertGreater(learn.propose(net,*context,limit=16)[1].sum(),bodies.sum())
        with self.assertRaises(ValueError):
            learn.propose(net,*context,limit=17)

    def test_ray_inversion(self):
        state,origin,goal,geometry,mu = situation()
        ctx = learn.context(state,origin,goal,geometry,mu)
        angles = np.array([.02,-.08])
        offsets = np.array([-.003,.002])
        travel = np.array([.098,.080])
        moves,ok = contact.rays(geometry,state[0,:2],angles,offsets,travel)
        self.assertTrue(ok.all())
        latent = learn.encode(ctx,state,geometry,moves,[0,0])
        expected = np.column_stack((angles,offsets,travel-.1))/ctx[4][0]
        np.testing.assert_allclose(latent[:,1:],expected,atol=1.e-12)

    def test_policy_loss(self):
        logp = np.array([-2.,-1.,-4.,-3.])
        returns = np.array([1.,-.5,-.5,-.5])
        loss,d = train.policy_loss(logp,returns)
        self.assertEqual(d[2],0.)
        self.assertLess(d[0],0.)
        self.assertGreater(d[1],0.)
        self.assertLess(train.policy_loss(logp-d,returns)[0],loss)
        self.assertAlmostEqual(train.policy_loss(logp[::-1],returns[::-1])[0],loss)

    def test_nearest_matches_across_order_only_on_same_body(self):
        a = np.zeros((3,5))
        a[0,0] = .001
        a[0,2] = -.002
        a[1,4] = .5/240.
        d = learn_audit.nearest(a,np.array([0,0,1]),np.zeros((2,5)),np.array([2,0]))
        np.testing.assert_allclose(d[:2],[2.,.5])
        self.assertTrue(np.isinf(d[2]))

    def test_measured_comparison(self):
        key = ('vector','east',0)
        x = np.ones(len(learn.FIELDS))
        a = Sample(key,'v104',x,np.array([0.,1.,0.,0.]),.7,True)
        b = Sample(key,'v104',x,np.array([1.,0.,0.,0.]),-.4,False)
        models = {n:train.initial() for n in learn_audit.NAMES}
        result = learn_audit.measured([(a,b)],{key:dict(horizon=dict(vector=dict(selected=False)))},models)
        self.assertEqual(result['summary']['minus_control']['mean_delta'],0.)
        self.assertEqual(result['summary']['weights']['opposite'],1)
        p = result['cases'][0]['weights']['p_alternative']
        self.assertAlmostEqual(result['summary']['weights']['mean_return'],.7-1.1*p)

    def test_reorient_generated_branch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases,plans = [],{}
            for j,s in enumerate(learn_audit.robot.FAMILIES):
                folder = root/'forks'/s
                folder.mkdir(parents=True)
                case = dict(case=0,selected=0,alternative=1,generation_contrast=j!=3)
                (folder/'schedule.json').write_text(json.dumps(dict(cases=[case])),encoding='utf8')
                flags = [j==0,j in (1,2)]
                plans[(root.name,s,0)] = dict(horizon=dict(finalists=[dict(generated=f) for f in flags]))
                cases.append(dict(split=s,case=0,factual_generated=flags[0],
                                  passes=[False,True],reward=[-1.,1.]))
            stats = learn_audit.contrasts(dict(cases=cases),root,plans)
            self.assertEqual(stats['pairs'],3)
            self.assertEqual(stats['generated_selected'],1)
            self.assertEqual(stats['generated_only'],2)
            self.assertEqual(stats['conventional_only'],1)
            self.assertAlmostEqual(stats['generated']['mean_return'],1./3)

    def test_all_gradients(self):
        rng = np.random.default_rng(14)
        net = train.initial()
        anchor = {k:v+rng.normal(size=v.shape)*.03 for k,v in net.items()}
        x = rng.uniform(-1.,1.,(9,len(learn.FIELDS)))
        y = np.column_stack((rng.integers(0,2,size=9),rng.normal(size=(9,3))))
        reward = rng.normal(size=9)
        g = train.gradients(net,x,y,reward,5,anchor,train.DIRECT)
        w = np.exp(.55*reward[:5])
        def objective(model):
            policy = learn.forward(model,x)[1:]
            lp = learn.density(*policy,y)[0]
            return (-lp[:5]@w/w.sum()
                    +train.DIRECT*train.policy_loss(lp[5:],reward[5:])[0]
                    +train.TRUST*train.divergence(learn.forward(anchor,x)[1:],policy)[0]
                    +.00025*sum(np.sum(model[k]**2) for k in ('w','v')))
        for k in net:
            noise = rng.normal(size=net[k].shape)
            eps = 1.e-6
            def f(a):
                return objective({**net,k:net[k]+a*noise})
            self.assertAlmostEqual(np.sum(g[k]*noise),(f(eps)-f(-eps))/(2.*eps),places=6)

    def test_schema_and_guard(self):
        net = train.initial()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'weights.npz'
            np.savez(path,**net,fields=learn.FIELDS,sd=learn.SD)
            for k,v in learn.load(path).items():
                np.testing.assert_array_equal(v,net[k])
            net['v'][0,2] = np.nan
            np.savez(path,**net,fields=learn.FIELDS,sd=learn.SD)
            with self.assertRaises(ValueError):
                learn.load(path)
        before = dict(mean_nll=3.,body_brier=.07)
        after = dict(before,kl=.1)
        self.assertTrue(train.keep(before,after))
        for k,v in [('kl',.31),('body_brier',.086),('mean_nll',3.121),('kl',np.nan)]:
            self.assertFalse(train.keep(before,{**after,k:v}))
