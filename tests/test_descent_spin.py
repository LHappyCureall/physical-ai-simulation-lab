"""V127 physical split, signed hypotheses, calibration and no look-ahead checks."""
import json
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'The frozen V90 predictor needs CPU PyTorch')
class SignedYaw(TestCase):
    @classmethod
    def setUpClass(cls):
        from descent_lab import spin,spin_windows,spin_fit
        cls.spin,cls.windows,cls.fit = spin,spin_windows,spin_fit
        cls.net = spin.load()
        with np.load(spin.DIR/'calibration.npz',allow_pickle=False) as z:
            i = np.flatnonzero((z['h']==4)&(z['count']<7))[-1]
            cls.keys = spin_windows.join(z)['key']
            cls.args = [z[k][i] for k in spin_fit.INPUTS]
            cls.history = list(zip(*(z[k][i] for k in spin.PAST[:-1]),strict=True))[:1]
        cls.s = spin.signals(cls.net['prior']['prior']['prior']['prior']['prior'],
                             *[a[None] for a in cls.args])
        cls.o = spin.observe(*spin.pack(cls.history,cls.args[0]),cls.args[3][None])
        cls.p = spin.predict(cls.net,cls.s,cls.o)

    def test_layout_disjointness(self):
        parts = self.windows.masks(dict(key=self.keys))
        np.testing.assert_array_equal(np.sum(list(parts.values()),0),np.ones(len(self.keys)))
        sets = [set(self.keys[v]) for v in parts.values()]
        self.assertEqual(sum(map(len,sets)),len(set(self.keys)))
        self.assertEqual(list(map(len,sets)),[1626,216,76])
        self.assertTrue(all(k.startswith('guard/') and int(k[-3:])>=8 for k in sets[-1]))
        with self.assertRaises(ValueError):
            self.windows.masks(dict(key=['descent/low/000']))
        meta = json.loads((self.spin.DIR/'fit.json').read_bytes())
        self.assertGreater(meta['history']['replayed'],0)
        self.assertEqual(meta['history']['examples'],sum(meta['history']['classes']))

    def test_distribution(self):
        p = self.p
        self.assertTrue((np.diff(p['tilt_prob'],axis=-1)<=0.).all())
        self.assertTrue(((p['tilt_prob']>=0.)&(p['tilt_prob']<=1.)).all())
        self.assertTrue(((p['tilt']>=0.)&(p['tilt']<=180.)).all())
        self.assertTrue((abs(p['correction'])<=np.pi/6.).all())
        self.assertTrue(np.all(p['mass']>0.))
        self.assertTrue(np.all(p['width']>0.))
        np.testing.assert_allclose(p['mass'].sum(-1),1.)
        self.assertTrue(np.all(p['turns_deg'][...,0]<-5.))
        self.assertTrue(np.all(p['turns_deg'][...,2]>5.))
        self.assertTrue(np.all(abs(p['turns_deg'][...,1])<=5.))
        self.assertTrue(np.all(p['spread_deg']>0.))
        self.assertTrue(np.all((p['radius']>0.)&(p['radius']<=180.)))
        self.assertTrue(np.all((p['prob']>=0.)&(p['prob']<=1.)))
        np.testing.assert_array_equal(self.fit.classify(np.array([-6.,-5.,0.,5.,6.])),[0,1,1,1,2])

    def test_memory(self):
        altered = dict(self.net,memory=np.zeros_like(self.net['memory']))
        z = self.spin.predict(altered,self.s,self.o)
        np.testing.assert_array_equal(z['raw'][:,0],self.p['raw'][:,0])
        self.assertGreater(np.max(abs(z['raw']-self.p['raw'])),1.e-5)

    def test_analytic_tail_and_width(self):
        mass = np.array([[.25,.5,.25]])
        turn = np.zeros((1,3))
        width = np.full_like(turn,10.)
        prob = self.spin.tail_mass(mass,turn,width,np.zeros(1))
        np.testing.assert_allclose(prob,np.exp(-3.))
        turn[0,0],turn[0,2] = -90.,90.
        wide = self.spin.tail_mass(mass,turn,width,np.zeros(1))
        self.assertGreater(float(wide[0]),.5)

    def test_prefix_and_online_api(self):
        obs,u,g,props,tiles,n = self.args
        args = *props,[tiles[:n]]
        old = g.copy()
        f = self.spin.forecast
        risk = []
        common = self.net,obs,[u[:i] for i in range(1,5)],[g[:i] for i in range(1,5)],*args
        mixed = f(*common,history=self.history,details=risk)
        self.assertEqual(risk,self.spin.risks(*common,history=self.history))
        np.testing.assert_array_equal(g,old)
        for i,record in enumerate(mixed,1):
            solo = f(self.net,obs,[u[:i]],[g[:i]],*args,history=self.history)[0]
            for expected,a,b in zip(mixed[-1],record,solo,strict=True):
                np.testing.assert_allclose(a,expected[:i],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
            for k,v in risk[i-1].items():
                np.testing.assert_allclose(self.p[k][0,0],v,rtol=0.,atol=1.e-10)
        p = self.p
        for a,b in zip(mixed[-1][1:],(self.s['delta']+p['shift'],p['radius'],p['prob']),strict=True):
            np.testing.assert_allclose(a,b[0],atol=1.e-10,rtol=0.)
        for a,b in zip(self.spin.apply(self.net,obs,u,g,*args,self.history),mixed[-1][:2],strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
        self.assertEqual(f(self.net,obs,[],[],*args),[])
        with self.assertRaises(ValueError):
            f(self.net,obs,[u],[],*args)

    def test_nospin_preserves_new_tilt(self):
        obs,u,g,props,tiles,n = self.args
        args = obs,[u],[g],*props,[tiles[:n]]
        p = self.spin.prior.forecast(self.net['prior'],*args,history=self.history)[0]
        records = []
        old = self.spin.forecast(self.net,*args,history=self.history,nospin=True,details=records)[0]
        new = self.spin.forecast(self.net,*args,history=self.history)[0]
        for x,y in zip(p,old,strict=True):
            np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(records[0]['tilt_prob'],self.p['tilt_prob'][0,0])
        np.testing.assert_array_equal(new[0][:,1:],old[0][:,1:])
        np.testing.assert_array_equal(new[0][:,0,:3],old[0][:,0,:3])
        np.testing.assert_allclose(np.linalg.norm(new[0][:,0,3:],axis=1),1.)
        np.testing.assert_allclose(new[1]-old[1],self.p['correction'][0],atol=1.e-9,rtol=0.)
        self.assertGreater(np.linalg.norm(new[1]-old[1]),1.e-6)
        np.testing.assert_allclose(self.spin.wrap(self.spin.yaw(new[0][:,0])-self.spin.yaw(g[:,0])),
                                   new[1],atol=1.e-9,rtol=0.)
