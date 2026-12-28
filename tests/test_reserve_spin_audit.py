"""V116 hindsight checks on V115 historical windows."""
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
        from reserve_lab import spin,spin_fit,spin_timing
        cls.spin,cls.diagnostic = spin,spin_timing
        net,uniform = spin.load(),spin.load(spin.DIR/'uniform.npz')
        with np.load(spin.DIR/'windows.npz',allow_pickle=False) as data:
            ix = np.flatnonzero(data['h']==4)[:12]
            args = [data[k][ix] for k in spin_fit.INPUTS]
            labels = data['profile'][ix,:,4]
            past = [data[k][ix] for k in spin.PAST]
        s = spin.signals(net['prior']['prior'],*args)
        o = spin.observe(*past,args[3])
        z = spin.predict(net,s,o)
        cls.base = net,uniform,s,o,z
        cls.truth = labels

    def test_mode_boundaries(self):
        eps = self.spin.MIN_SPIN
        peak = np.array([-1.,-eps,0.,eps,1.])
        np.testing.assert_array_equal(self.diagnostic.classify(peak),[0,1,1,1,2])

    def test_terminal_loss_preserves_all_prior_suffixes(self):
        from reserve_lab.spin_audit import observation_check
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

    def test_replay_strata_include_boundary_values(self):
        rows = [dict(index=i,alternatives=dict(v111=v,no_replay=31.,v115=29.))
                for i,v in enumerate((30.,30.1,60.,60.1))]
        draws = np.array([[0,1,2,3],[1,1,1,1],[2,0,2,0]])
        groups = self.diagnostic.replay_effect(rows,draws)
        self.assertEqual([g['windows'] for g in groups],[1,2,1])
        self.assertEqual([g['uniform_tail'] for g in groups],[1,2,1])
        self.assertEqual(sum(g['replayed_tail'] for g in groups),0)
        self.assertEqual(groups[1]['comparison']['gain_ci95'],[2.,2.])
        self.assertIsNone(self.diagnostic.replay_effect(rows[:2],draws)[2]['comparison'])

    def test_truth_cannot_enter_the_online_variants(self):
        a,*_ = self.diagnostic.ablate(*self.base,self.truth)
        b,*_ = self.diagnostic.ablate(*self.base,-self.truth)
        for k in a:
            if k!='oracle_mode':
                np.testing.assert_array_equal(a[k],b[k])
        self.assertGreater(np.max(abs(a['oracle_mode']-b['oracle_mode'])),1.e-5)
        for k in ('no_replay','hard_gate','uncalibrated_gate','equal_gate','no_integral','no_history'):
            self.assertGreater(np.max(abs(a[k]-a['v115'])),1.e-6)

    def test_last_mode_holds_the_preceding_mixture_fixed(self):
        net,_,s,_,z = self.base
        x = self.spin.features(s,z['parent'])
        variants,_,_,changes,_,_ = self.diagnostic.ablate(*self.base,self.truth)
        for mode,y in enumerate(changes):
            for j in range(4):
                w = z['weights'].copy()
                w[:,j] = np.eye(3)[mode]
                terms = self.spin.candidates(s,x,z,w)[1]
                da = np.clip((terms*net['gain']).sum(-1),-.75,.75)
                np.testing.assert_allclose(y[:,j],z['parent']['shift'][:,j]+da[:,j],atol=1.e-12)
        chosen = z['weights'][:,0].argmax(-1)
        best = np.stack(changes,-1)[np.arange(len(chosen)),0,chosen]
        np.testing.assert_allclose(variants['hard_gate'][:,0],best,atol=1.e-12)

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
