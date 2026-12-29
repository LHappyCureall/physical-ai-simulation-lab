"""Check V123 hidden-state controls and tilt reliability on calibration data."""
from unittest import TestCase,skipIf
import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Frozen V90 model needs CPU PyTorch')
class SpecialistAudit(TestCase):
    @classmethod
    def setUpClass(cls):
        from guard_lab import spin,spin_fit,spin_timing
        cls.audit = spin_timing
        model = spin.load()
        control = spin.load(spin.DIR/'uniform.npz')
        with np.load(spin.DIR/'calibration.npz',allow_pickle=False) as data:
            ix = np.flatnonzero(data['h']==4)[:8]
            args = [data[k][ix] for k in spin_fit.INPUTS]
            past = [data[k][ix] for k in spin.PAST]
        s = spin.signals(model['prior']['prior']['prior']['prior'],*args)
        o = spin.observe(*past,args[3])
        cls.variants = spin_timing.ablate(model,control,s,o)

    def test_memory_absent_at_start(self):
        v = self.variants
        np.testing.assert_array_equal(v['v123']['shift'][:,0],v['no_memory']['shift'][:,0])
        self.assertGreater(np.max(abs(v['v123']['shift']-v['no_memory']['shift'])),1.e-5)

    def test_interventions_are_active(self):
        base = self.variants['v123']
        for key in ('no_sweep','uniform','no_replay_head','v119'):
            alt = self.variants[key]
            self.assertGreater(np.max(abs(base['shift']-alt['shift'])),1.e-5)
            np.testing.assert_array_equal(base['angular'],alt['angular'])

    def test_ordinal_calibration(self):
        p = np.array([[.4,.3,.1],[0.,0.,0.],[.6,.2,.1]])
        event = dict(tilt_measured=[0.,5.,45.],prior_tilt=[2.,2.,2.],tilt=[1.,6.,44.],tilt_prob=p)
        score = self.audit.reliability([event])
        self.assertEqual(score['exposures'],3)
        self.assertEqual(score['high'],2)
        self.assertEqual(score['v123_high_mae'],1.)
        self.assertEqual(score['v123_flat_mae'],1.)
        self.assertEqual([z['observed'] for z in score['events']],[2,1,1])
        np.testing.assert_allclose([z['expected'] for z in score['events']],[1.,.5,.2])
        for z in score['events']:
            self.assertEqual(sum(t['bodies'] for t in z['bins']),3)
        p[1,2] = .9
        with self.assertRaises(ValueError):
            self.audit.reliability([event])

    def test_no_overturns(self):
        zeros = np.zeros(3)
        event = dict(tilt_measured=zeros,prior_tilt=zeros,tilt=zeros,tilt_prob=np.zeros((3,3)))
        score = self.audit.reliability([event])
        self.assertIsNone(score['v123_high_mae'])
        self.assertEqual(score['events'][-1]['brier'],0.)
