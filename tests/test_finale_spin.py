"""V119. Verify 3D rotation, transport, layout separation and online forecasting."""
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
        from finale_lab import spin,spin_windows,spin_fit
        cls.spin,cls.windows = spin,spin_windows
        cls.net = spin.load()
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as z:
            i = np.flatnonzero((z['h']==4)&(z['count']<7))[-1]
            cls.keys = z['key']
            cls.args = [z[k][i] for k in spin_fit.INPUTS]
            cls.history = list(zip(*(z[k][i] for k in spin.PAST[:-1]),strict=True))[:1]
        cls.s = spin.signals(cls.net['prior']['prior']['prior'],*[a[None] for a in cls.args])
        cls.o = spin.observe(*spin.pack(cls.history,cls.args[0]),cls.args[3][None])
        cls.p = spin.predict(cls.net,cls.s,cls.o)

    def test_split_by_layout(self):
        parts = self.windows.masks(dict(key=self.keys))
        np.testing.assert_array_equal(np.sum(list(parts.values()),0),np.ones(len(self.keys)))
        sets = [set(self.keys[v]) for v in parts.values()]
        self.assertEqual(sum(map(len,sets)),len(set(self.keys)))
        self.assertEqual(list(map(len,sets)),[1274,320,108])
        self.assertEqual(set(k.split('/')[0] for k in sets[-1]),{'reserve'})
        with self.assertRaises(ValueError):
            self.windows.masks(dict(key=['finale/low/000']))

    def test_control_uses_same_windows(self):
        a,b = [json.loads((self.spin.DIR/f).read_text()) for f in ('fit.json','direct.json')]
        for k in ('inputs','parent','loss','replay'):
            self.assertEqual(a[k],b[k])
        r = a['replay']
        self.assertEqual(r['effective'],r['unique']+2*(r['over_30']+r['over_60']))
        self.assertGreater(r['over_60'],0)
        plain = self.spin.predict(self.spin.load(self.spin.DIR/'direct.npz'),self.s,self.o)
        self.assertGreater(np.linalg.norm(plain['shift']-self.p['shift']),1.e-6)
        self.assertTrue(a['transport'])
        self.assertFalse(b['transport'])

    def test_transport(self):
        p = self.p
        raw = p['angular']
        self.assertEqual(raw.shape,(1,4,9,4,3))
        self.assertTrue((p['tilt']>=0.).all())
        inc = p['exchange']
        np.testing.assert_allclose(inc[...,2,:],inc[...,0,:]+inc[...,1,:],atol=1.e-15)
        np.testing.assert_allclose(np.diff(raw[:,:,[4,5,6,8]].sum(-2),axis=2),inc[...,2,:]*1000.,atol=1.e-12)
        np.testing.assert_allclose(np.diff(p['curve'][...,[4,5,6,8]],axis=-1),p['inc'][...,0]*1000.)

    def test_sign_invariant_logarithm(self):
        from finale_lab.spin_fit import distance,residual
        from scipy.spatial.transform import Rotation
        heading = np.array([np.pi-1.e-9,-3.,0.,2.])
        q = Rotation.random(len(heading),random_state=123).as_quat()
        v = residual(heading,q)
        np.testing.assert_allclose(residual(heading,-q),v)
        got = self.spin.compose(heading,v)
        np.testing.assert_allclose(distance(got,-q),0.,atol=5.e-6)
        np.testing.assert_allclose(np.linalg.norm(got,axis=-1),1.)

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
