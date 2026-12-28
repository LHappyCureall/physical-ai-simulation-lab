"""Verify the phase clock, integral labels and same-layout timing comparisons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires CPU PyTorch')
class Timing(TestCase):
    def setUp(self):
        from anchor_lab import spin_timing,spin_windows
        self.clock,self.labels = spin_timing,spin_windows
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.stem = Path(self.tmp.name)/'sample'
        props = dict(inertias_kg_m2=[np.eye(3).ravel().tolist()])
        self.stem.with_suffix('.json').write_text(json.dumps(dict(properties=props)))

    def sample(self,hz=240,interrupted=False):
        state = np.zeros((301,3,13))
        state[:,:,6] = 1.
        state[:,0,12] = .75
        contact = np.zeros((300,3,3))
        contact[[50,52],0,2] = .001
        contact[50,0,1] = .002
        contact[123,0,1] = 1.e-7
        contact[208:216,0,1] = .003
        phase = np.zeros(100)
        phase[10:90] = 2
        if interrupted:
            phase[38] = 1
        np.savez(self.stem.with_suffix('.npz'),hz=hz,state=state,ticks=[0,100,200,300],
                 phase=np.tile(phase,3),contact=contact)

    def test_phase_landmarks_and_contact_threshold(self):
        self.sample()
        x = self.labels.phases(self.stem)
        np.testing.assert_allclose(x[:,0],[1.,0.,1.])
        np.testing.assert_allclose(x[:,1],[.5,0.,-.025])
        np.testing.assert_allclose(x[:,3:].sum(-1),.75*100/240)
        a,b,c = self.clock.measured(self.stem)
        self.assertEqual(a['hit_ticks'],2)
        self.assertAlmostEqual(a['onset_measured_ms'],40/.24)
        self.assertAlmostEqual(a['last_measured_ms'],42/.24)
        self.assertIsNone(b['onset_measured_ms'])
        self.assertIsNone(b['last_measured_ms'])
        self.assertLess(c['onset_measured_ms'],0.)
        self.assertGreater(c['last_measured_ms'],0.)

    def test_invalid_clock(self):
        self.sample(hz=120)
        with self.assertRaises(ValueError):
            self.labels.phases(self.stem)
        self.sample(interrupted=True)
        with self.assertRaises(ValueError):
            self.labels.phases(self.stem)

    def test_paired_bootstrap(self):
        ids = np.array([0,0,1])
        samples = np.array([[0,0,0],[1,1,1],[0,1,2],[2,2,2]])
        x = self.clock.comparison(ids,[20.,20.,5.],[10.,10.,7.],samples)
        self.assertEqual(x['first'],15.)
        self.assertEqual(x['second'],9.)
        self.assertLess(x['gain_ci95'][0],0.)
        self.assertGreater(x['gain_ci95'][1],0.)
        self.assertIsNone(self.clock.comparison([],[],[],samples))

    def test_temporal_ablations(self):
        from anchor_lab import spin,spin_fit
        net = spin.load()
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as z:
            i = np.flatnonzero(z['h']==4)[0]
            fields = [z[k][i:i+1] for k in spin_fit.INPUTS]
        s = spin.signals(net['prior'],*fields)
        z = spin.predict(net,s)
        x = self.clock.ablate(net,s,z)
        np.testing.assert_array_equal(x['v106'],z['shift'])
        np.testing.assert_array_equal(x['v102'],np.zeros_like(z['shift']))
        self.assertAlmostEqual(x['no_memory'][0,0],x['v106'][0,0])
        self.assertGreater(abs(x['no_memory'][:,1:]-x['v106'][:,1:]).max(),1.e-7)
        self.assertTrue(all(np.all(np.isfinite(row)) for row in x.values()))
