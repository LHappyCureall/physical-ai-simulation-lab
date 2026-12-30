"""V150. Causality, angular momentum mixtures and rare event replay."""
from unittest import TestCase

import numpy as np

from belief_lab import spin
from belief_lab.spin_windows import checked, DIR, masks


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
            for key in ('prob','radius','reverse_prob'):
                self.assertAlmostEqual(live[key],first[key],places=7)
        self.assertAlmostEqual(output[2][0],live['radius'])
        self.assertAlmostEqual(output[3][0],live['prob'])
        self.assertTrue(np.logical_and(output[3]>=0.,output[3]<=1.).all())

    def test_ablation_restores_v148(self):
        result,reference,_ = self.evaluate(nospin=True)
        for a,b in zip(result,reference,strict=True):
            np.testing.assert_array_equal(a,b)
        output,_,_ = self.evaluate()
        np.testing.assert_allclose(np.linalg.norm(output[0][:,0,3:],axis=-1),1.,atol=1.e-7)
        np.testing.assert_array_equal(output[0][:,1:],reference[0][:,1:])

    def test_reflected_hypotheses(self):
        x = np.random.default_rng(15001).normal(size=(8,4,len(self.net['center'])))
        def forecast(z):
            return spin.hypotheses(spin.latent(self.net,z),np.full((8,1),.0005),self.net['temperature'])
        a,b = forecast(x),forecast(x*self.net['mirror'])
        np.testing.assert_allclose(a['angular_mass'].sum(-1),1.)
        for k,sign in [('angular_mass',1),('angular_peak',-1),('angular_yaw_deg',-1)]:
            np.testing.assert_allclose(a[k],sign*b[k][...,::-1],atol=1.e-8)
        np.testing.assert_allclose(a['step_deg'],-b['step_deg'],atol=1.e-8)
        np.testing.assert_allclose(a['moment_spread_deg'],b['moment_spread_deg'],atol=1.e-8)
        neg,zero,pos = np.moveaxis(a['angular_peak'],-1,0)
        self.assertTrue((neg < -spin.MIN_SPIN).all())
        self.assertTrue((abs(zero) <= spin.MIN_SPIN).all())
        self.assertTrue((pos > spin.MIN_SPIN).all())

    def test_diagnostics_consistent(self):
        _,_,live = self.evaluate()
        mass,peak,turn = [np.array(live[k]) for k in ('angular_mass','angular_peak','angular_yaw_deg')]
        self.assertAlmostEqual(live['momentum_mean'],float(mass@peak))
        self.assertAlmostEqual(live['momentum_sd']**2,float(mass@(peak-mass@peak)**2))
        self.assertAlmostEqual(live['moment_spread_deg']**2,float(mass@(turn-mass@turn)**2))

    def test_replay_excludes_padding_and_held_out_labels(self):
        from belief_lab.spin_fit import replay_indices
        valid = np.array([[1,0],[1,1],[1,1],[0,0]],bool)
        step = np.array([[0.,150.],[0.,-40.],[0.,1.],[40.,40.]])
        severe = np.array([[0,1],[0,0],[0,1],[1,1]],bool)
        order,rare = replay_indices(valid,step,severe)
        np.testing.assert_array_equal(order,[0,1,2,1,2])
        np.testing.assert_array_equal(rare,[[0,0],[0,1],[0,1],[0,0]])

    def test_release_split(self):
        groups = masks(dict(key=np.array(['repeat/high/008','pivot/low/004','brake/west/002',
                                          'repeat/high/008','brake/west/002'])))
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
