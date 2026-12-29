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
        from phase_lab import spin_audit, spin_replay
        cls.audit, cls.replay = spin_audit, spin_replay

    def test_reversals(self):
        ids = np.array([0,0,1])
        draws = np.array([[0,0],[1,1],[0,1]])
        hit = np.array([True,True,False])
        prob = np.array([.7,.8,.2])
        proxy = np.array([.3,.9,.5])
        score = self.replay.reversals
        z = score(hit,prob,proxy,.5,ids,draws,self.audit.loss)
        self.assertEqual(z['observed'],2)
        self.assertAlmostEqual(z['expected'],1.7)
        self.assertAlmostEqual(z['constant']['brier']['first'],.25)
        self.assertAlmostEqual(z['constant']['brier']['second'],(.09+.04+.04)/3.)
        self.assertAlmostEqual(z['v135_proxy']['brier']['first'],.25)
        with self.assertRaises(ValueError):
            score(hit,prob+1.,proxy,.5,ids,draws,self.audit.loss)

    def test_same_prefix_variant_controls(self):
        from phase_lab import spin, spin_fit
        net = spin.load()
        with np.load(spin.DIR/'calibration.npz',allow_pickle=False) as z:
            ids = np.flatnonzero(z['h']==4)[:3]
            s = spin.signals(spin.base(net['prior']),*(z[k][ids] for k in spin_fit.INPUTS))
            o = spin.observe(*(z[k][ids] for k in spin.PAST),z['props'][ids])
        z = spin.predict(net,s,o)
        variants = self.replay.alternatives(net,s,o,z)
        blind = variants['no_new_vision']['prob']
        self.assertTrue(np.isfinite(blind).all())
        self.assertGreater(abs(blind-z['prob']).max(),1.e-5)
        for name,q in variants.items():
            value = q['quaternion']
            self.assertEqual(value.shape,(3,4,4))
            np.testing.assert_allclose(np.linalg.norm(value,axis=-1),1.,atol=1.e-8)
            self.assertGreater(abs(value-z['quaternion']).max(),1.e-5,name)

    def test_native_and_shared_targets(self):
        rows = [dict(index=0, prior=55., error=30., prior_p=.8, p=.1),
                dict(index=0, prior=22., error=20., prior_p=.2, p=.2),
                dict(index=1, prior=30., error=50., prior_p=.1, p=.9)]
        draws = np.array([[0, 0], [1, 1], [0, 1]])
        risk = self.audit.risk(rows, .2, draws)
        self.assertEqual((risk['v135']['observed'], risk['v139']['observed']), (1,1))
        self.assertAlmostEqual(risk['v135']['brier'], (.04+.04+.01)/3.)
        shared = risk['v135_on_v139']
        self.assertAlmostEqual(shared['brier']['first'], (.64+.04+.81)/3.)
        self.assertAlmostEqual(shared['brier']['second'], (.01+.04+.01)/3.)
        self.assertGreater(shared['log_loss']['gain_ci95'][0], 0.)
        self.assertIsNone(self.audit.risk([], .2, draws))

    def test_frozen_shortlist_preserves_hard_blocks_and_preflight(self):
        metadata = dict(gap_mm=[1.,2.,3.], tilt=[1.,1.,1.], tilt_prob=[.1,.1,.1],
                        mass=[.1,.8,.1], turns_deg=[-5.,0.,5.], spread_deg=2.,
                        angular_mass=[.4,.1,.5],angular_peak=[-.5,0.,.5],angular_yaw_deg=[-3.,1.,4.])
        rows = [dict(**metadata, blocked=i==2, angular_m=.002*p, total_m=.002*p,
                     prob=p, radius=10.) for i,p in enumerate((.05,.3,.01))]
        previous = [dict(r, prob=p, angular_m=.002*p) for r,p in zip(rows,(.4,.05,.01))]
        pool = [dict(commands=[[float(j),0.]]) for j in range(3)]
        plan = dict(horizon=dict(finalists=pool),
                    descent128=dict(proposed=0, selected=1, rows=rows))
        result = self.replay.choice(plan, previous)
        self.assertEqual((result['proposed'], result['proposed_v135'], result['issued']), (0,1,1))
        self.assertTrue(result['changed_contact'])
        self.assertFalse(result['flagged_v135'])
        self.assertTrue(result['flagged_v139'])
        pool[1]['commands'] = pool[0]['commands']
        self.assertFalse(self.replay.choice(plan, previous)['changed_contact'])
        rows[2]['risk_block'] = True
        previous[2]['blocked'] = False
        self.assertEqual(self.replay.choice(plan, previous)['proposed_v135'],1)
        rows[2]['risk_block'] = False
        with self.assertRaises(ValueError):
            self.replay.choice(plan, previous)

    def test_later_rgbd_start_matches_endpoint_on_same_layout(self):
        windows = [dict(push=i+2, steps=[dict(rotation_after_deg=50.-15*i)]*(4-i))
                   for i in range(4)]
        cases = [dict(split='low',case=0,windows=windows), dict(split='low',case=1,windows=[])]
        result = self.audit.refresh(cases, np.array([[0,0],[1,1],[0,1]]))
        self.assertEqual(result['layouts'], 1)
        self.assertEqual([r['gain_deg'] for r in result['by_start']], [0.,15.,30.,45.])
        for w,value in zip(windows,[10.,45.,30.,5.],strict=True):
            w['steps'][-1]['rotation_reference_deg'] = value
        old = self.replay.refresh_reference(cases, np.array([[0,0],[1,1],[0,1]]))
        rows = self.replay.jumps(result,old)
        self.assertEqual(rows[0]['v135']['introduced'],1)
        self.assertEqual(rows[1]['v135']['resolved'],1)
        self.assertEqual(rows[0]['v139']['introduced'],0)
        old['rows'][0]['case'] += 1
        self.assertRaises(ValueError,self.replay.jumps,result,old)
