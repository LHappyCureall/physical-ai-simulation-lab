"""V95 training isolation, angular error, conformal calibration and dispatch parity."""
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires CPU PyTorch for frozen V90')
class AngularForecast(TestCase):
    @classmethod
    def setUpClass(cls):
        from lateral_lab import spin,spin_fit,spin_windows
        cls.spin,cls.fit,cls.windows = spin,spin_fit,spin_windows
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as z:
            cls.data = dict(z)
        cls.net = spin.load()
        i = np.flatnonzero((cls.data['h']==4)&(cls.data['count']<7))[-1]
        cls.sample = [cls.data[k][i] for k in spin_fit.INPUTS]

    def test_frozen_layout_partitions(self):
        groups = self.windows.masks(self.data)
        np.testing.assert_array_equal(sum(v.astype(int) for v in groups.values()),np.ones(len(self.data['key'])))
        sets = {k:set(self.data['key'][v]) for k,v in groups.items()}
        self.assertEqual(sum(map(len,sets.values())),len(set(self.data['key'])))
        self.assertTrue(all(k.startswith(('recovery/','relay/')) for k in sets['calibration']))
        self.assertFalse(any(k.startswith('lateral/') for k in self.data['key']))
        self.assertEqual([len(sets[k]) for k in ('fit','tune','calibration')],[814,153,94])

    def test_per_layout_maximum(self):
        # With nine layouts the 90% finite-sample rank is nine. A single
        # maximum among repeated states must count even when all others are zero.
        tab = dict(layout=np.repeat(np.arange(9),5),horizon=np.zeros(45,int))
        x = np.zeros(45)
        x[3] = 7.
        rows = self.fit.calibration(tab,x)
        self.assertEqual(rows[0],dict(layouts=9,quantile=7.))
        self.assertEqual(rows[1],dict(layouts=0,quantile=180.))
        self.assertEqual(self.fit.quantile(np.arange(8)),180.)
        self.assertEqual(self.fit.quantile(np.arange(99)),89.)

    def test_rotation_distance_and_quaternion_sign(self):
        nominal = np.radians([179.,-179.,0.,0.])
        half = np.radians([-179.,179.,0.,0.])*.5
        q = np.stack([half*0.,half*0.,np.sin(half),np.cos(half)],-1)
        q[2] = np.array([1.,0.,0.,1.])/np.sqrt(2.)
        q[3] = [1.,0.,0.,0.]
        for sign in (-1.,1.):
            np.testing.assert_allclose(self.fit.errors(nominal,q*sign),[2.,2.,90.,180.],atol=1.e-10)
        np.testing.assert_allclose(self.spin.wrap(np.radians([181.,-181.])),np.radians([-179.,179.]))

    def test_reflection_parity(self):
        rng = np.random.default_rng(6)
        odd,even = rng.normal(size=(12,11)),rng.normal(size=(12,16))
        a,b = self.spin.basis(self.net,odd,even)
        c,d = self.spin.basis(self.net,-odd,even)
        np.testing.assert_allclose(a,-c)
        np.testing.assert_allclose(b,d)
        h = np.arange(12)%4
        x,r,p = self.spin.update(self.net,a,b,h)
        y,s,q = self.spin.update(self.net,c,d,h)
        np.testing.assert_allclose(x,-y)
        np.testing.assert_allclose(r,s)
        np.testing.assert_allclose(p,q)

    def test_no_lookahead_or_mutation(self):
        obs,cmd,g,props,tiles,n = self.sample
        args = *props,[tiles[:n]]
        saved = g.copy()
        net = self.net
        runs = self.spin.forecast(net,obs,[cmd[:i] for i in range(1,5)],[g[:i] for i in range(1,5)],*args)
        np.testing.assert_array_equal(saved,g)
        for i,record in enumerate(runs,1):
            solo = self.spin.forecast(net,obs,[cmd[:i]],[g[:i]],*args)[0]
            for expected,a,b in zip(runs[-1],record,solo,strict=True):
                np.testing.assert_allclose(a,expected[:i],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
            self.assertTrue(np.all((record[2]>0.)&(record[2]<=180.)))
            self.assertTrue(np.all((record[3]>=0.)&(record[3]<=1.)))

    def test_keeps_translation_and_neighbor_state(self):
        obs,cmd,g,props,tiles,n = self.sample
        args = *props,[tiles[:n]]
        old,_ = self.spin.prior.apply(self.net['prior'],obs,cmd,g,*args)
        new,delta = self.spin.apply(self.net,obs,cmd,g,*args)
        np.testing.assert_array_equal(new[:,1:],old[:,1:])
        np.testing.assert_array_equal(new[:,0,:3],old[:,0,:3])
        np.testing.assert_allclose(np.linalg.norm(new[:,0,3:],axis=1),1.)
        self.assertGreater(np.linalg.norm(new[:,0,3:]-old[:,0,3:]),1.e-6)
        actual = self.spin.wrap(self.spin.yaw(new[:,0])-self.spin.yaw(g[:,0]))
        np.testing.assert_allclose(actual,delta,atol=1.e-9,rtol=0.)

    def test_bad_commands(self):
        obs,cmd,g,props,tiles,n = self.sample
        args = *props,[tiles[:n]]
        self.assertEqual(self.spin.forecast(self.net,obs,[],[],*args),[])
        for cmds,guides in (([cmd],[]),([cmd[:2]],[g]),([cmd[:0]],[g[:0]])):
            with self.assertRaises(ValueError):
                self.spin.forecast(self.net,obs,cmds,guides,*args)

    def test_calibration_matches_online(self):
        # Compare a runtime example with the padded, batched training convention.
        obs,u,g,props,tiles,n = self.sample
        forecast = self.spin.forecast(self.net,obs,[u],[g],*props,[tiles[:n]])[0]
        args = [v[None] for v in self.sample]
        with torch.no_grad():
            pred = self.net['prior'](*(torch.as_tensor(x,dtype=torch.double) for x in args)).numpy()
        paths = g[None].copy()
        paths[:,:,0,:2] += pred[:,:,:2]
        paths[:,:,0,3:] = pred[:,:,2:6]
        xy = self.spin.features(*args,paths,pred[:,:,6])
        change,radius,prob = self.spin.update(self.net,*self.spin.basis(self.net,*xy),np.arange(4))
        for a,b in zip(forecast[1:],(pred[:,:,6]+change,radius,prob),strict=True):
            np.testing.assert_allclose(a,b[0],atol=1.e-9,rtol=0.)
