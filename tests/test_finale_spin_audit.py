"""V120 hindsight checks on V119 historical windows."""
from unittest import TestCase,skipIf
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'The V90 predictor needs CPU PyTorch')
class Diagnostics(TestCase):
    @classmethod
    def setUpClass(cls):
        from finale_lab import spin,spin_fit,spin_timing
        cls.spin,cls.diagnostic = spin,spin_timing
        net,direct = spin.load(),spin.load(spin.DIR/'direct.npz')
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as data:
            ix = np.flatnonzero(data['h']==4)[:12]
            args = [data[k][ix] for k in spin_fit.INPUTS]
            labels = data['angular'][ix]
            past = [data[k][ix] for k in spin.PAST]
        s = spin.signals(net['prior']['prior']['prior'],*args)
        o = spin.observe(*past,args[3])
        z = spin.predict(net,s,o)
        cls.base = net,direct,s,o,z
        cls.truth = labels

    def test_mode_boundaries(self):
        eps = self.spin.MIN_SPIN
        peak = np.array([-1.,-eps,0.,eps,1.])
        np.testing.assert_array_equal(self.diagnostic.classify(peak),[0,1,1,1,2])

    def test_terminal_loss_preserves_all_prior_suffixes(self):
        from finale_lab.spin_audit import observation_check
        with TemporaryDirectory() as root:
            folder = Path(root)/'paired'/'west'
            folder.mkdir(parents=True)
            poses = np.ones((4,3,7))
            poses[-1,1,:] = np.nan
            def write():
                np.savez(folder/'full-001.npz',observed=poses,actions=np.zeros((3,5)),
                         ticks=np.arange(4),state=np.ones((4,3,13)))
            write()
            windows = [dict(push=2,steps=[{},{}]),dict(push=3,steps=[{}])]
            cases = [dict(split='west',case=1,windows=windows)]
            args = Path(root),'paired','full',cases
            lost = observation_check(*args)
            self.assertEqual(lost,[dict(index=0,split='west',case=1,push=3,bodies=[1],suffixes=2)])
            windows[0]['steps'].pop()
            with self.assertRaises(ValueError):
                observation_check(*args)
            windows[0]['steps'].append({})
            poses[2,1,:] = np.nan
            write()
            with self.assertRaises(ValueError):
                observation_check(*args)

    def test_labels_only_change_oracle(self):
        a,*_ = self.diagnostic.ablate(*self.base,self.truth)
        b,*_ = self.diagnostic.ablate(*self.base,-self.truth)
        for k in a:
            if k!='oracle_angular':
                np.testing.assert_array_equal(a[k],b[k])
        self.assertGreater(np.max(abs(a['oracle_angular']-b['oracle_angular'])),1.e-5)
        for k in ('no_rest','direct','no_integral','no_history'):
            self.assertGreater(np.max(abs(a[k]-a['v119'])),1.e-8)

    def test_spin_and_orbit_are_counted_once(self):
        a = np.zeros((9,4,3))
        a[5:,0,2] = 3.
        a[5:,1,2] = -1.
        a[5:,3,2] = -2.
        row = dict(profile_valid=[True]*9,angular=np.zeros_like(a),angular_measured=a,
                   tilt=[1.,2.,3.],tilt_measured=[0.,2.,3.])
        metrics = self.diagnostic.transport([row])
        impulse = metrics['increments']
        self.assertEqual(impulse['samples'],3)
        np.testing.assert_allclose(np.array(impulse['rmse'])[:,2],[np.sqrt(3),np.sqrt(3),0.])
        self.assertEqual(metrics['tilt']['mae_deg'],[1.,0.,0.])
        row['profile_valid'][5] = False
        metrics = self.diagnostic.transport([row])
        self.assertEqual(metrics['curves']['samples'],8)
        self.assertEqual(metrics['increments']['samples'],1)
        np.testing.assert_array_equal(metrics['increments']['rmse'],np.zeros((3,3)))
        row['profile_valid'][6] = False
        self.assertIsNone(self.diagnostic.transport([row])['increments'])

    def test_recompute_measured_spin(self):
        from finale_lab.spin_windows import profiles
        root = self.spin.DIR.parents[1]
        stem = root/'reserve/paired/west/full-001'
        if not stem.with_suffix('.npz').is_file():
            self.skipTest('V116 physical trajectory missing')
        a,b = profiles(stem)
        self.assertGreater(b[-1,1],90.)
        self.assertLess(b[-1,0],1.)
        with np.load(self.spin.DIR/'windows.npz',allow_pickle=False) as z:
            i = np.flatnonzero(z['key']=='reserve/west/001')
            self.assertEqual(len(i),2)
            np.testing.assert_allclose(a[1:],z['angular'][i[0],:2])
            np.testing.assert_allclose(b[1:],z['peak_tilt'][i[0],:2])

    def test_sign_calibration_omits_unresolved_peaks(self):
        rows = [dict(index=i,measured_mode=i,predicted_mode=i,mode_prob=np.eye(3)[i],
                     mode_uncalibrated=[.3,.4,.3],positive=.5*i,positive_uncalibrated=.5)
                for i in range(3)]
        draws = np.array([[0,1,2],[1,1,1],[2,0,2]])
        data = self.diagnostic.mode_scores(rows,draws)
        self.assertEqual(data['correct'],3)
        self.assertEqual(data['brier']['second'],0.)
        self.assertEqual(data['positive_brier']['second'],0.)
        self.assertEqual(sum(q['windows'] for q in data['sign_bins']),2)
        rows[0]['mode_prob'][1] = -.1
        with self.assertRaises(ValueError):
            self.diagnostic.mode_scores(rows,draws)
