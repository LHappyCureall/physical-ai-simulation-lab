"""Numerical invariants, data separation and live V102 dispatch checks."""
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires CPU PyTorch for frozen V98')
class AngularMixture(TestCase):
    @classmethod
    def setUpClass(cls):
        from vector_lab import spin,spin_fit,spin_windows
        cls.spin,cls.fit,cls.windows = spin,spin_fit,spin_windows
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as z:
            cls.data = dict(z)
        cls.net = spin.load()
        i = np.flatnonzero((cls.data['h']==4)&(cls.data['count']<7))[-1]
        cls.sample = [cls.data[k][i] for k in spin_fit.INPUTS]

    def test_split(self):
        groups = self.windows.masks(self.data)
        np.testing.assert_array_equal(sum(v.astype(int) for v in groups.values()),np.ones(len(self.data['key'])))
        sets = {k:set(self.data['key'][v]) for k,v in groups.items()}
        self.assertEqual(sum(map(len,sets.values())),len(set(self.data['key'])))
        self.assertTrue(all(k.startswith('tandem/') for k in sets['calibration']))
        self.assertFalse(any(k.startswith('vector/') for k in self.data['key']))
        self.assertEqual([len(sets[k]) for k in ('fit','tune','calibration')],[814,354,106])

    def test_arbitrary_quaternion_shapes(self):
        angle = np.radians([[179.,-179.,0.,0.],[30.,-15.,0.,0.]])
        half = np.radians([[-179.,179.,0.,0.],[30.,0.,15.,0.]])*.5
        q = np.stack([half*0.,half*0.,np.sin(half),np.cos(half)],-1)
        q[0,2] = np.array([1.,0.,0.,1.])/np.sqrt(2.)
        q[0,3] = [1.,0.,0.,0.]
        for sign in (-1.,1.):
            np.testing.assert_allclose(self.fit.errors(angle,q*sign),[[2.,2.,90.,180.],[0.,15.,15.,0.]],atol=1.e-6)

    def test_balance_and_continuity(self):
        # Unit spin, then linear decay through zero, then equal reverse spin.
        raw = np.array([[0.,0.,0.],[-2.,2.,0.],[0.,0.,0.]])
        inc,tail,area = self.spin.prior.integrate(np.array(1.),raw)
        np.testing.assert_array_equal(inc,raw)
        np.testing.assert_array_equal(tail,[1.,-1.,-1.])
        self.assertAlmostEqual(area,-.025)
        rng = np.random.default_rng(98)
        d,t,_ = self.spin.prior.integrate(np.ones((2,4)),rng.normal(size=(2,4,3,3)))
        np.testing.assert_allclose(d[...,0]+d[...,1],d[...,2],atol=1.e-14)
        np.testing.assert_allclose(np.diff(t,axis=2),d[:,:,1:,0],atol=1.e-14)

    def test_reflecting_the_signed_features_swaps_branches(self):
        obs,u,g,props,tiles,n = [v[None] for v in self.sample]
        s = self.spin.signals(self.net['prior'],obs,u,g,props,tiles,n)
        h = self.spin.predict(self.net,s)
        mirrored = dict(s,odd=-s['odd'],phase=-s['phase'])
        q = self.spin.predict(self.net,mirrored)
        np.testing.assert_allclose(h['weights'],q['weights'][...,::-1],atol=1.e-12)
        np.testing.assert_allclose(h['peak'],-q['peak'][...,::-1],atol=1.e-12)
        np.testing.assert_allclose(h['shift'],-q['shift'],atol=1.e-12)
        np.testing.assert_allclose(h['ambiguity'],q['ambiguity'],atol=1.e-12)
        np.testing.assert_allclose(h['risk'],q['risk'],atol=1.e-12)

    def test_two_distinct_balanced_modes(self):
        s = self.spin.signals(self.net['prior'],*[v[None] for v in self.sample])
        h = self.spin.predict(self.net,s)
        np.testing.assert_allclose(h['weights'].sum(-1),1.)
        self.assertTrue(np.all((h['weights']>=0.)&(h['weights']<=1.)))
        self.assertTrue(np.all(h['peak']*self.spin.SIGNS>0.))
        inc = h['inc']
        np.testing.assert_allclose(inc[...,0]+inc[...,1],inc[...,2],atol=1.e-12)
        np.testing.assert_allclose(h['peak'][...,None]+np.cumsum(inc[...,0],axis=-1),
                                   h['tail'],atol=1.e-12)
        mean = np.sum(h['weights']*h['offsets'],axis=-1)
        np.testing.assert_allclose(h['shift'],np.clip(mean*self.net['gain'],-.32,.32))
        np.testing.assert_allclose(h['shift'][:,0],0.)

    def test_second_push_prefix(self):
        obs,cmd,g,props,tiles,n = self.sample
        args = *props,[tiles[:n]]
        saved = g.copy()
        runs = self.spin.forecast(self.net,obs,[cmd[:i] for i in range(1,5)],[g[:i] for i in range(1,5)],*args)
        np.testing.assert_array_equal(saved,g)
        for i,record in enumerate(runs,1):
            solo = self.spin.forecast(self.net,obs,[cmd[:i]],[g[:i]],*args)[0]
            for expected,a,b in zip(runs[-1],record,solo,strict=True):
                np.testing.assert_allclose(a,expected[:i],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
            self.assertTrue(np.all((record[2]>0.)&(record[2]<=180.)))
            self.assertTrue(np.all((record[3]>=0.)&(record[3]<=1.)))

    def test_preserves_motion_and_matches_prior(self):
        obs,cmd,g,props,tiles,n = self.sample
        args = *props,[tiles[:n]]
        old,prior,r,p = self.spin.prior.forecast(self.net['prior'],obs,[cmd],[g],*args)[0]
        s = self.spin.signals(self.net['prior'],*[v[None] for v in self.sample])
        np.testing.assert_allclose(s['delta'][0],prior,atol=1.e-9)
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
        for cmds,guides in (([cmd],[]),([cmd[:2]],[g]),([cmd[:0]],[g[:0]]),([cmd.repeat(2,0)],[g.repeat(2,0)])):
            with self.assertRaises(ValueError):
                self.spin.forecast(self.net,obs,cmds,guides,*args)

    def test_calibration_matches_online(self):
        obs,u,g,props,tiles,n = self.sample
        forecast = self.spin.forecast(self.net,obs,[u],[g],*props,[tiles[:n]])[0]
        s = self.spin.signals(self.net['prior'],*[v[None] for v in self.sample])
        z = self.spin.predict(self.net,s)
        change = z['shift']
        radius,prob = self.spin.intervals(self.net,z)
        for a,b in zip(forecast[1:],(s['delta']+change,radius,prob),strict=True):
            np.testing.assert_allclose(a,b[0],atol=1.e-9,rtol=0.)
