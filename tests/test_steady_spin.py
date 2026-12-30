"""V155. Swept contacts, signed corrections and causal probability forecasts."""
from unittest import TestCase

import numpy as np

from steady_lab import spin
from steady_lab.spin_windows import checked, DIR, masks


class AngularReplay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = spin.load()
        cls.d = checked(DIR)
        cls.i = int(np.flatnonzero(cls.d['h']==4)[0])

    def evaluate(self,n=4,*,nospin=False):
        d,i = self.d,self.i
        hist = [(d['past'][i,j],d['moves'][i,j],d['seen'][i,j],d['impulses'][i,j])
                for j in range(d['completed'][i])]
        layout = [d['tiles'][i,:d['count'][i]]]
        args = (d['obs'][i],[d['commands'][i,:n]],[d['guide'][i,:n]],*d['props'][i],layout)
        details = []
        current = spin.forecast(self.net,*args,history=hist,nospin=nospin,details=details)[0]
        reference = spin.prior.forecast(self.net['prior'],*args,history=hist)[0]
        return current,reference,details[0]

    def test_prefix_does_not_depend_on_future_commands(self):
        output,_,live = self.evaluate()
        for k in range(1,4):
            shorter,_,first = self.evaluate(k)
            for a,b in zip(shorter,output,strict=True):
                np.testing.assert_allclose(a,b[:k],atol=1.e-8,rtol=0.)
            for key in ('prob','radius','reverse_prob','angular_update_deg'):
                self.assertAlmostEqual(live[key],first[key],places=7)
        self.assertAlmostEqual(output[2][0],live['radius'])
        self.assertAlmostEqual(output[3][0],live['prob'])
        self.assertTrue(np.logical_and(output[3]>=0.,output[3]<=1.).all())

    def test_ablation_restores_v150(self):
        result,reference,_ = self.evaluate(nospin=True)
        for a,b in zip(result,reference,strict=True):
            np.testing.assert_array_equal(a,b)
        output,_,_ = self.evaluate()
        np.testing.assert_allclose(np.linalg.norm(output[0][:,0,3:],axis=-1),1.,atol=1.e-7)
        np.testing.assert_array_equal(output[0][:,1:],reference[0][:,1:])

    def test_reflected_corrections(self):
        x = np.random.default_rng(15501).normal(size=(8,4,len(self.net['center'])))
        a = spin.latent(self.net,x)
        b = spin.latent(self.net,x*self.net['mirror'])
        np.testing.assert_allclose(a[...,:3],-b[...,:3],atol=1.e-12)
        np.testing.assert_allclose(a[...,3:],b[...,3:],atol=1.e-12)
        np.testing.assert_allclose(spin.heads(a)[0],-spin.heads(b)[0],atol=1.e-12)

    def test_swept_tile_parallel_face_and_miss(self):
        def contact(y):
            obs = np.zeros((1,3,7))
            obs[0,0,1] = y
            obs[:,:,6] = 1.
            s = dict(obs=obs,commands=np.array([[[-.08,0.,.08,0.,.5]]]),
                     initial139=np.zeros((1,1)),paths=obs[:,None],tiles=np.zeros((1,1,2)),
                     count=np.array([1]))
            return spin.slab(s,dict(quaternion=obs[:,None,0,3:]))
        odd,even = contact(.005)
        negative,same = contact(-.005)
        np.testing.assert_allclose(negative,-np.stack(odd))
        np.testing.assert_allclose(same,even)
        self.assertGreater(odd[0][0,0],0.)
        self.assertEqual(even[4][0,0],1)
        self.assertEqual(contact(.04)[1][4][0,0],0.)

    def test_reversal_dead_band(self):
        profile = np.zeros((4,9))
        profile[:,4] = [-.1,.1,.001,.1]
        profile[:,6] = [.2,-.4,-1.,-.01]
        profile[:,0] = -.3
        np.testing.assert_array_equal(spin.reversed_spin(profile),[True,True,False,False])
        _,_,live = self.evaluate()
        self.assertEqual(live['switch_prob'],0.)
        self.assertTrue(0<=live['reverse_prob']<=1)

    def test_diagnostics_consistent(self):
        _,_,live = self.evaluate()
        mass,peak,turn = [np.array(live[k]) for k in ('angular_mass','angular_peak','angular_yaw_deg')]
        self.assertAlmostEqual(live['momentum_mean'],float(mass@peak))
        self.assertAlmostEqual(live['momentum_sd']**2,float(mass@(peak-mass@peak)**2))
        self.assertAlmostEqual(live['moment_spread_deg']**2,float(mass@(turn-mass@turn)**2))

    def test_replay_excludes_padding_and_held_out_labels(self):
        from steady_lab.spin_fit import replay_indices
        valid = np.array([[1,0],[1,1],[1,1],[0,0]],bool)
        step = np.array([[0.,150.],[0.,-40.],[0.,1.],[40.,40.]])
        severe = np.array([[0,1],[0,0],[0,1],[1,1]],bool)
        order,rare = replay_indices(valid,step,severe,np.zeros_like(severe))
        np.testing.assert_array_equal(order,[0,1,2,1,2])
        np.testing.assert_array_equal(rare,[[0,0],[0,1],[0,1],[0,0]])

    def test_release_split(self):
        groups = masks(dict(key=np.array(['belief/high/008','pivot/low/004','repeat/west/002',
                                          'belief/high/008','repeat/west/002'])))
        np.testing.assert_array_equal(sum(groups.values()),np.ones(5))
        np.testing.assert_array_equal(groups['fit'],[0,1,0,0,0])
        np.testing.assert_array_equal(groups['check'],[1,0,0,1,0])
        self.assertTrue(masks(self.d)['check'].all())

    def test_malformed_queue(self):
        with self.assertRaises(ValueError):
            spin.forecast(self.net,None,[[]],[[]],0.,0.,0.,None)

    def test_short_and_long_queues_share_one_batch(self):
        d,i = self.d,self.i
        queues = [d['commands'][i,:1],d['commands'][i]]
        guides = [d['guide'][i,:1],d['guide'][i]]
        layout = [d['tiles'][i,:d['count'][i]]]
        short,long = spin.forecast(self.net,d['obs'][i],queues,guides,*d['props'][i],layout)
        for a,b in zip(short,long,strict=True):
            np.testing.assert_allclose(a,b[:1],atol=1.e-8,rtol=0.)
