"""Held-out forecast matching, rare-event scoring and fixed-pool controls."""
from unittest import TestCase, skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None, 'Angular replay requires CPU PyTorch')
class SpinAudit(TestCase):
    @classmethod
    def setUpClass(cls):
        from pivot_lab import spin_audit, spin_replay
        cls.audit, cls.replay = spin_audit, spin_replay

    def test_signed_profiles(self):
        ids = np.array([0,0,1])
        draws = np.array([[0,0],[1,1],[0,1]])
        peaks = np.tile([-1.,0.,1.],(3,1))
        measured = np.zeros((3,9))
        measured[:,4] = [-1.,0.,1.]
        result = self.replay.signed(np.eye(3),peaks,measured,np.zeros(3),ids,draws)
        self.assertEqual(result['correct'],3)
        self.assertEqual(result['observed'],[1,1,1])
        self.assertEqual(result['brier'],0.)
        self.assertAlmostEqual(result['absolute_error']['first'],2/3)
        self.assertEqual(result['absolute_error']['second'],0.)
        self.assertRaises(ValueError,self.replay.signed,np.ones((3,3)),peaks,measured,np.zeros(3),ids,draws)

    def test_same_prefix_variant_controls(self):
        from pivot_lab import spin, spin_fit
        net = spin.load()
        with np.load(spin.DIR/'calibration.npz',allow_pickle=False) as z:
            ids = np.flatnonzero(z['h']==4)[:3]
            s = spin.signals(spin.base(net['prior']),*(z[k][ids] for k in spin_fit.INPUTS))
            o = spin.observe(*(z[k][ids] for k in spin.PAST),z['props'][ids])
        z = spin.predict(net,s,o)
        variants,blind = self.replay.alternatives(net,s,o,z)
        self.assertTrue(np.isfinite(blind).all())
        self.assertGreater(abs(blind-z['prob']).max(),1.e-5)
        for name,value in variants.items():
            self.assertEqual(value.shape,(3,4,4))
            np.testing.assert_allclose(np.linalg.norm(value,axis=-1),1.,atol=1.e-8)
            self.assertGreater(abs(value-z['quaternion']).max(),1.e-5,name)

    def test_native_and_shared_targets(self):
        rows = [dict(index=0, prior=55., error=30., prior_p=.8, p=.1),
                dict(index=0, prior=22., error=20., prior_p=.2, p=.2),
                dict(index=1, prior=30., error=50., prior_p=.1, p=.9)]
        draws = np.array([[0, 0], [1, 1], [0, 1]])
        risk = self.audit.risk(rows, .2, draws)
        self.assertEqual((risk['v131']['observed'], risk['v135']['observed']), (1,1))
        self.assertAlmostEqual(risk['v131']['brier'], (.04+.04+.01)/3.)
        shared = risk['v131_on_v135']
        self.assertAlmostEqual(shared['brier']['first'], (.64+.04+.81)/3.)
        self.assertAlmostEqual(shared['brier']['second'], (.01+.04+.01)/3.)
        self.assertGreater(shared['log_loss']['gain_ci95'][0], 0.)
        self.assertIsNone(self.audit.risk([], .2, draws))

    def test_frozen_shortlist_preserves_hard_blocks_and_preflight(self):
        metadata = dict(gap_mm=[1.,2.,3.], tilt=[1.,1.,1.], tilt_prob=[.1,.1,.1],
                        mass=[.1,.8,.1], turns_deg=[-5.,0.,5.], spread_deg=2.)
        rows = [dict(**metadata, blocked=i==2, angular_m=.002*p, total_m=.002*p,
                     prob=p, radius=10.) for i,p in enumerate((.05,.3,.01))]
        previous = [dict(r, prob=p, angular_m=.002*p) for r,p in zip(rows,(.4,.05,.01))]
        pool = [dict(commands=[[float(j),0.]]) for j in range(3)]
        plan = dict(horizon=dict(finalists=pool),
                    descent128=dict(proposed=0, selected=1, rows=rows))
        result = self.replay.choice(plan, previous)
        self.assertEqual((result['proposed'], result['proposed_v131'], result['issued']), (0,1,1))
        self.assertTrue(result['changed_contact'])
        self.assertFalse(result['flagged_v131'])
        self.assertTrue(result['flagged_v135'])
        pool[1]['commands'] = pool[0]['commands']
        self.assertFalse(self.replay.choice(plan, previous)['changed_contact'])
        previous[2]['blocked'] = False
        with self.assertRaises(ValueError):
            self.replay.choice(plan, previous)

    def test_later_rgbd_start_matches_endpoint_on_same_layout(self):
        windows = [dict(push=i+2, steps=[dict(rotation_after_deg=50.-15*i)]*(4-i))
                   for i in range(4)]
        cases = [dict(split='low',case=0,windows=windows), dict(split='low',case=1,windows=[])]
        result = self.audit.refresh(cases, np.array([[0,0],[1,1],[0,1]]))
        self.assertEqual(result['layouts'], 1)
        self.assertEqual([r['gain_deg'] for r in result['by_start']], [0.,15.,30.,45.])
