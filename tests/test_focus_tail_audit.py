"""Held-out forecast matching, rare-event scoring and fixed-pool controls."""
from unittest import TestCase, skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None, 'Angular replay requires CPU PyTorch')
class TailAudit(TestCase):
    @classmethod
    def setUpClass(cls):
        from focus_lab import tail_audit, tail_replay
        cls.audit, cls.replay = tail_audit, tail_replay

    def test_probability_boundaries(self):
        p = np.asarray(self.audit.EDGES)
        y = p > .15
        result = self.audit.reliability(p, y)
        self.assertEqual([b['n'] for b in result['bins']], [1,1,1,1,1,1,2])
        self.assertAlmostEqual(result['ece'], float(abs(p-y).mean()))
        self.assertTrue(np.isfinite(self.audit.loss(p, ~y)).all())
        for bad in (np.nan, np.inf, -.01, 1.01):
            with self.assertRaises(ValueError):
                self.audit.reliability(np.asarray([bad]), np.asarray([False]))

    def test_native_and_shared_targets(self):
        rows = [dict(index=0, prior=55., error=30., prior_p=.8, p=.1),
                dict(index=0, prior=22., error=20., prior_p=.2, p=.2),
                dict(index=1, prior=30., error=50., prior_p=.1, p=.9)]
        draws = np.array([[0, 0], [1, 1], [0, 1]])
        risk = self.audit.risk(rows, .2, draws)
        self.assertEqual((risk['v127']['observed'], risk['v131']['observed']), (1,1))
        self.assertAlmostEqual(risk['v127']['brier'], (.04+.04+.01)/3.)
        shared = risk['v127_on_v131']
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
        self.assertEqual((result['proposed'], result['proposed_v127'], result['issued']), (0,1,1))
        self.assertTrue(result['changed_contact'])
        self.assertFalse(result['flagged_v127'])
        self.assertTrue(result['flagged_v131'])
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
