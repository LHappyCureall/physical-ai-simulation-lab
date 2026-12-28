"""Counterfactual labels, support provenance and continuous action replay on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from reach_lab import contact
from rescue_lab import learn,learn_audit,learn_data,learn_support
from vector_lab import train as vector


class Counterfactual(TestCase):
    def test_censored_requires_shadow(self):
        v = dict(fallback=True,support=.4,kept=0)
        h = dict(selected=0,finalists=[dict(generated=False,feasible=True)])
        with self.assertRaises(ValueError):
            learn_data.label(v,h)
        shadow = dict(fallback=True,probability=.4,issued=True,supported=True,selected=True)
        self.assertTrue(learn_data.label(v,h,shadow))
        self.assertFalse(learn_data.label(v,h,{**shadow,'selected':False,'supported':False}))
        with self.assertRaises(ValueError):
            learn_data.label(v,h,{**shadow,'supported':False})
        with self.assertRaises(ValueError):
            learn_data.label({**v,'fallback':False},h,{**shadow,'fallback':False})

    def test_retried_queue_is_not_primary(self):
        h = dict(finalists=[dict(generated=True,feasible=True)])
        self.assertTrue(learn_audit.feasible_first(h))
        h['rescue'] = dict(primary=dict(finalists=[dict(generated=True,feasible=False)]))
        self.assertFalse(learn_audit.feasible_first(h))
        h['rescue']['primary']['finalists'][0]['feasible'] = True
        with self.assertRaises(ValueError):
            learn_audit.feasible_first(h)

    def test_sweep_is_prior_to_selection(self):
        scores = np.array([23.,19.,15.,9.,12.,18.])
        x = learn.sweep_features(scores,3)
        np.testing.assert_allclose(x[:2],[-.6,-.3])
        np.testing.assert_array_equal(learn.sweep_features(scores[[2,0,1,5,4,3]],3),x)
        self.assertTrue(np.isfinite(learn.sweep_features([1.,2.],2)).all())
        for args in (([2.,1.],3),([np.inf],1),([],0)):
            with self.assertRaises(ValueError):
                learn.sweep_features(*args)

    def test_disjoint_source_roles(self):
        for i in range(27):
            self.assertEqual(learn_data.partition(('anchor','east',i)),'fit')
            self.assertEqual(learn_data.partition(('ablate108','east',i)),'fit')
        self.assertEqual(learn_data.partition(('vector','west',23)),'retain')
        self.assertEqual(learn_data.partition(('vector','west',25)),'test')

    def test_excluded_family_does_not_train_its_own_estimator(self):
        rng = np.random.default_rng(112)
        rows = [(('anchor',s,i),rng.normal(size=len(learn.SUPPORT)),i%3!=0)
                for s in ('low','high','west','east') for i in range(12)]
        def held(rows):
            _,report = learn_support.train(rows)
            return [(r['probability'],r['cutoff']) for r in report['cases'] if r['split']=='west']
        altered = [(key,x,not label if key[1]=='west' else label) for key,x,label in rows]
        np.testing.assert_array_equal(held(rows),held(altered))
        with self.assertRaises(ValueError):
            learn_support.train(rows+rows[:1])

    def test_sampler_and_probability(self):
        state = np.zeros((3,7))
        state[:,6] = 1.
        state[:,:2] = [[.42,.0],[.575,.06],[.56,-.082]]
        origin = state.copy()
        origin[0,0] -= .028
        args = state,origin,np.array([.52,0.]),contact.frame(state,[np.zeros((1,2))]*3),.32
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'net.npz'
            net = {**vector.initial(),**{k:np.zeros(s) for k,s in learn.EXTRA.items()}}
            net['calibration'][0] = -.4
            net['cutoff'][0] = .65
            np.savez(path,**net,fields=learn.FIELDS,sd=learn.SD,support=learn.SUPPORT)
            saved = learn.load(path)
            kwargs = dict(scores_mm=[12.,20.,18.],generated=1)
            self.assertEqual(learn.support(saved,*args,**kwargs),.5)
            self.assertEqual(learn.support(saved,*args,scores_mm=[10.],generated=0),0.)
            self.assertTrue(learn.support(saved,*args,**kwargs)<learn.threshold(saved))
            np.testing.assert_array_equal(learn.propose(saved,*args)[0],learn.propose(net,*args)[0])
