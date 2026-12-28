"""V115. Check the replay population, sign symmetry, feedback and candidate ABI."""
import json
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'The frozen V90 predictor needs CPU PyTorch')
class AngularModes(TestCase):
    @classmethod
    def setUpClass(cls):
        from reserve_lab import spin,spin_windows,spin_fit
        cls.spin,cls.windows = spin,spin_windows
        cls.net = spin.load()
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as z:
            i = np.flatnonzero((z['h']==4)&(z['count']<7))[-1]
            cls.keys = z['key']
            cls.args = [z[k][i] for k in spin_fit.INPUTS]
            cls.history = list(zip(*(z[k][i] for k in spin.PAST[:-1]),strict=True))[:1]
        cls.s = spin.signals(cls.net['prior']['prior'],*[a[None] for a in cls.args])
        cls.o = spin.observe(*spin.pack(cls.history,cls.args[0]),cls.args[3][None])
        cls.p = spin.predict(cls.net,cls.s,cls.o)

    def test_split_by_layout(self):
        parts = self.windows.masks(dict(key=self.keys))
        np.testing.assert_array_equal(np.sum(list(parts.values()),0),np.ones(len(self.keys)))
        sets = [set(self.keys[v]) for v in parts.values()]
        self.assertEqual(sum(map(len,sets)),len(set(self.keys)))
        self.assertEqual(list(map(len,sets)),[1168,318,108])
        self.assertEqual(set(k.split('/')[0] for k in sets[-1]),{'rescue'})
        with self.assertRaises(ValueError):
            self.windows.masks(dict(key=['reserve/low/000']))

    def test_control_uses_same_windows(self):
        a,b = [json.loads((self.spin.DIR/f).read_text()) for f in ('fit.json','uniform.json')]
        for k in ('inputs','parent'):
            self.assertEqual(a[k],b[k])
        r = a['replay']
        self.assertEqual(r['with_repeats'],r['unique']+2*(r['over_30']+r['over_60']))
        self.assertGreater(r['over_60'],0)
        self.assertEqual(b['replay']['with_repeats'],r['unique'])
        plain = self.spin.predict(self.spin.load(self.spin.DIR/'uniform.npz'),self.s,self.o)
        self.assertGreater(np.linalg.norm(plain['shift']-self.p['shift']),1.e-6)

    def test_modes_and_impulses(self):
        p = self.p
        w = p['weights']
        np.testing.assert_allclose(w.sum(-1),1.,atol=1.e-11)
        self.assertTrue(np.all((w>=0.)&(w<=1.)))
        np.testing.assert_allclose((w[...,None]*p['branch']).sum(-2),p['curve'])
        peaks = p['branch'][...,4]
        self.assertTrue((peaks[...,0]<=-self.spin.MIN_SPIN).all())
        self.assertTrue((peaks[...,2]>=self.spin.MIN_SPIN).all())
        self.assertTrue((abs(peaks[...,1])<=self.spin.MIN_SPIN).all())
        inc = p['inc']
        np.testing.assert_allclose(inc[...,2],inc[...,0]+inc[...,1],atol=1.e-15)
        np.testing.assert_allclose(inc[...,2],p['parent']['inc'][...,2])
        np.testing.assert_allclose(np.diff(p['curve'][...,[4,5,6,8]],axis=-1),inc[...,0]*1000.)

    def test_mirrored_evidence_swaps_modes(self):
        x = self.spin.features(self.s,self.p['parent'])
        mirror = self.spin.profiles(self.net,dict(x,odd=-x['odd']))
        np.testing.assert_allclose(self.p['weights'][...,::-1],mirror['weights'],atol=1.e-12)
        np.testing.assert_allclose(self.p['branch'][...,::-1,:],-mirror['branch'])
        np.testing.assert_allclose(self.p['offsets'][...,::-1,:],-mirror['offsets'])
        np.testing.assert_allclose(self.p['positive'],1.-mirror['positive'],atol=1.e-12)

    def test_prefix_and_online_api(self):
        obs,u,g,props,tiles,n = self.args
        args = *props,[tiles[:n]]
        old = g.copy()
        f = self.spin.forecast
        mixed = f(self.net,obs,[u[:i] for i in range(1,5)],[g[:i] for i in range(1,5)],
                  *args,history=self.history)
        np.testing.assert_array_equal(g,old)
        for i,record in enumerate(mixed,1):
            solo = f(self.net,obs,[u[:i]],[g[:i]],*args,history=self.history)[0]
            for expected,a,b in zip(mixed[-1],record,solo,strict=True):
                np.testing.assert_allclose(a,expected[:i],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
        p = self.p
        for a,b in zip(mixed[-1][1:],(self.s['delta']+p['shift'],p['radius'],p['prob']),strict=True):
            np.testing.assert_allclose(a,b[0],atol=1.e-10,rtol=0.)
        self.assertTrue(((p['radius']>0.)&(p['radius']<=180.)).all())
        self.assertTrue(((p['prob']>=0.)&(p['prob']<=1.)).all())
        for a,b in zip(self.spin.apply(self.net,obs,u,g,*args,self.history),mixed[-1][:2],strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
        self.assertEqual(f(self.net,obs,[],[],*args),[])
        with self.assertRaises(ValueError):
            f(self.net,obs,[u],[],*args)

    def test_parent_coordinates(self):
        obs,u,g,props,tiles,n = self.args
        args = *props,[tiles[:n]]
        old,base = self.spin.prior.apply(self.net['prior'],obs,u,g,*args,history=self.history)
        new,delta = self.spin.apply(self.net,obs,u,g,*args,history=self.history)
        np.testing.assert_array_equal(new[:,1:],old[:,1:])
        np.testing.assert_array_equal(new[:,0,:3],old[:,0,:3])
        np.testing.assert_allclose(np.linalg.norm(new[:,0,3:],axis=1),1.)
        np.testing.assert_allclose(delta-base,self.p['correction'][0],atol=1.e-9,rtol=0.)
        self.assertGreater(np.linalg.norm(delta-base),1.e-6)
        np.testing.assert_allclose(self.spin.wrap(self.spin.yaw(new[:,0])-self.spin.yaw(g[:,0])),
                                   delta,atol=1.e-9,rtol=0.)
