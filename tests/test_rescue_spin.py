"""Check every input to the V111 spin observer and held-out suffix prediction."""
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires CPU PyTorch for frozen V106')
class ContinuousSpin(TestCase):
    @classmethod
    def setUpClass(cls):
        from rescue_lab import spin,spin_fit,spin_windows
        cls.spin,cls.fit,cls.windows = spin,spin_fit,spin_windows
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as z:
            cls.data = dict(z)
        cls.net = spin.load()
        i = np.flatnonzero((cls.data['h']==4)&(cls.data['count']<7))[-1]
        cls.sample = [cls.data[k][i] for k in spin_fit.INPUTS]
        cls.history = list(zip(*(cls.data[k][i] for k in spin.PAST[:-1]),strict=True))[:1]

    def test_independent_layout_splits(self):
        groups = self.windows.masks(self.data)
        np.testing.assert_array_equal(sum(v.astype(int) for v in groups.values()),np.ones(len(self.data['key'])))
        sets = {k:set(self.data['key'][v]) for k,v in groups.items()}
        self.assertEqual(sum(map(len,sets.values())),len(set(self.data['key'])))
        self.assertTrue(all(k.startswith('anchor/') for k in sets['calibration']))
        self.assertFalse(any(k.startswith('rescue/') for k in self.data['key']))
        self.assertEqual([len(sets[k]) for k in ('fit','tune','calibration')],[814,567,105])

    def test_history_prefix_ignores_future_measurements(self):
        poses = np.zeros((4,3,7))
        poses[:,:,-1] = 1.
        poses[2:,:,:] = np.nan
        cmds = np.zeros((3,5))
        cmds[1:,:] = np.nan
        forces = np.full((6,3),np.nan)
        forces[:2] = 1.
        history = self.spin.history_from(poses,cmds,forces,[0,2,4,6],1)
        self.assertEqual(history[0][3],6.)
        arrays = self.spin.pack(history,poses[1])
        self.assertTrue(all(np.isfinite(x).all() for x in arrays))
        self.assertEqual(arrays[-1][0],1)
        with self.assertRaises(ValueError):
            self.spin.pack(history*5,poses[1])
        with self.assertRaises(ValueError):
            self.spin.pack(self.spin.history_from(poses,cmds,forces,[0,2,4,6],2),poses[2])

    def test_window_alignment(self):
        n = 5
        fixture = [np.arange(n*9).reshape(n,9),np.arange(n*5).reshape(n,5),
                   np.zeros((n+1,3,7)),np.arange(n)]
        for k in range(1,n):
            record = self.windows.aligned(fixture,n-k)
            self.assertEqual(record['previous'][-1],fixture[0][k-1,4])
            self.assertEqual(record['profile'][0,4],fixture[0][k,4])
            self.assertEqual(record['completed'],k)
            self.assertEqual(record['impulses'][-1],k-1)
        np.testing.assert_allclose(self.data['momentum'][...,2]*1000.,self.data['profile'][...,4],atol=1.e-9)

    def test_linear_integral(self):
        t = self.spin.CLOCK
        self.assertAlmostEqual(self.spin.integral(2.+3.*t),.0004)
        self.assertAlmostEqual(self.spin.integral(np.abs(t)),.00001)
        self.assertAlmostEqual(self.spin.integral(-t),0.)

    def inputs(self):
        s = self.spin.signals(self.net['prior'],*[v[None] for v in self.sample])
        feedback = self.spin.pack(self.history,self.sample[0])
        return s,self.spin.observe(*feedback,self.sample[3][None])

    def test_feedback_is_causal_and_active(self):
        s,o = self.inputs()
        predicted = self.spin.predict(self.net,s,o)
        changed = dict(o,x=o['x'].copy())
        changed['x'][:,1:] += .5
        masked = self.spin.predict(self.net,s,changed)
        np.testing.assert_array_equal(predicted['shift'],masked['shift'])
        self.assertEqual(float(abs(predicted['observed'][:,1:]).sum()),0.)
        none = self.spin.predict(self.net,s,dict(o,mask=np.zeros_like(o['mask'])))
        self.assertGreater(float(abs(predicted['curve']-none['curve']).max()),1.e-7)
        self.assertGreater(float(abs(predicted['prob']-none['prob']).max()),1.e-7)

    def test_profile_impulses_and_bounds(self):
        s,o = self.inputs()
        z = self.spin.predict(self.net,s,o)
        self.assertEqual(z['curve'].shape,(1,4,9))
        inc = z['inc']
        np.testing.assert_allclose(inc[...,0]+inc[...,1],inc[...,2],atol=1.e-13)
        np.testing.assert_allclose(inc[...,2],s['reference_inc'][...,2],atol=1.e-13)
        np.testing.assert_allclose(np.diff(z['curve'][...,[4,5,6,8]],axis=-1),inc[...,0]*1000.)
        np.testing.assert_allclose(z['shift'],np.clip((z['terms']*self.net['gain']).sum(-1),-.75,.75))

    def test_reflection_of_signed_features(self):
        s,o = self.inputs()
        a = self.spin.predict(self.net,s,o)
        mirrored = dict(s,odd=-s['odd'],turn=-s['turn'],reference_inc=-s['reference_inc'])
        feedback = dict(o,x=-o['x'],odd=-o['odd'])
        b = self.spin.predict(self.net,mirrored,feedback)
        for k in ('risk','radius','prob'):
            np.testing.assert_allclose(a[k],b[k],atol=1.e-12)
        for k in ('shift','curve','inc','observed'):
            np.testing.assert_allclose(a[k],-b[k],atol=1.e-12)

    def test_api_and_prefix(self):
        obs,cmd,g,props,tiles,n = self.sample
        args = *props,[tiles[:n]]
        saved = g.copy()
        runs = self.spin.forecast(self.net,obs,[cmd[:i] for i in range(1,5)],[g[:i] for i in range(1,5)],
                                  *args,history=self.history)
        np.testing.assert_array_equal(saved,g)
        for i,record in enumerate(runs,1):
            solo = self.spin.forecast(self.net,obs,[cmd[:i]],[g[:i]],*args,history=self.history)[0]
            for expected,a,b in zip(runs[-1],record,solo,strict=True):
                np.testing.assert_allclose(a,expected[:i],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
            self.assertTrue(np.all((record[2]>0.)&(record[2]<=180.)))
            self.assertTrue(np.all((record[3]>=0.)&(record[3]<=1.)))
        for a,b in zip(self.spin.apply(self.net,obs,cmd,g,*args,history=self.history),runs[-1][:2],strict=True):
            np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)

    def test_preserves_translation_and_neighbors(self):
        obs,cmd,g,props,tiles,n = self.sample
        args = *props,[tiles[:n]]
        old,prior,_,_ = self.spin.prior.forecast(self.net['prior'],obs,[cmd],[g],*args)[0]
        s,o = self.inputs()
        np.testing.assert_allclose(s['delta'][0],prior,atol=1.e-9)
        new,delta = self.spin.apply(self.net,obs,cmd,g,*args,history=self.history)
        np.testing.assert_array_equal(new[:,1:],old[:,1:])
        np.testing.assert_array_equal(new[:,0,:3],old[:,0,:3])
        np.testing.assert_allclose(np.linalg.norm(new[:,0,3:],axis=1),1.)
        self.assertGreater(np.linalg.norm(new[:,0,3:]-old[:,0,3:]),1.e-6)
        actual = self.spin.wrap(self.spin.yaw(new[:,0])-self.spin.yaw(g[:,0]))
        np.testing.assert_allclose(actual,delta,atol=1.e-9,rtol=0.)

    def test_calibration_matches_online(self):
        obs,u,g,props,tiles,n = self.sample
        run = self.spin.forecast(self.net,obs,[u],[g],*props,[tiles[:n]],history=self.history)[0]
        s,o = self.inputs()
        z = self.spin.predict(self.net,s,o)
        for a,b in zip(run[1:],(s['delta']+z['shift'],z['radius'],z['prob']),strict=True):
            np.testing.assert_allclose(a,b[0],atol=1.e-9,rtol=0.)
