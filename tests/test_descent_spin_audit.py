"""Regression checks on forecast alignment, retractions and uncertainty diagnostics."""
from unittest import TestCase, skipIf
import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'The historical replay uses CPU PyTorch')
class Audit(TestCase):
    @classmethod
    def setUpClass(cls):
        from descent_lab import spin_timing,spin_audit
        cls.audit,cls.timing = spin_audit,spin_timing

    def test_physics_after_stop_does_not_change_the_last_issued_endpoint(self):
        frames = np.zeros((11,3,13))
        frames[...,6] = 1.
        frames[8:,1,6] = 0.
        frames[8:,1,3] = 1.
        frames[3,0,12] = -3.
        ticks = np.array([0,6])
        phase = np.array([0,1,2,2,3,4,0,1,0,0])
        props = dict(masses_kg=[.1,.2,.4],inertias_kg_m2=np.repeat(np.eye(3)[None],3,0)*.001)
        row, = self.timing.measured(frames,ticks,phase,props)
        self.assertEqual(row['tilt_measured'],[0.,0.,0.])
        self.assertEqual(row['peak_tick'],3)
        self.assertEqual(row['angular_measured'][4][0],[0.,0.,-3.])
        self.assertEqual(sum(row['profile_valid']),1)
        for invalid in (np.zeros_like(phase),np.array([0,1,2,2,3,4,0,1,0,2])):
            with self.assertRaises(ValueError):
                self.timing.measured(frames,ticks,invalid,props)

    def test_checked_replacement_is_the_one_replayed(self):
        values = np.tile([.2,.1,.02],(3,1)).tolist()
        a = dict(tilt_prob=values,tilt=[2.]*3,turns_deg=[-12.,1.,9.],mass=[.1,.2,.7],
                 spread_deg=12.,radius=21.,prob=.02)
        b = dict(a,spread_deg=21.)
        c = dict(a,tilt_measured=[.1,.3,.6],push=2)
        trial = dict(split='low',case=0,steps=[c])
        search = dict(queue_length=1,stroke=1,selected_index=1,descent128=dict(rows=[b,a],selected=1))
        item = dict(split='low',case=0,full=dict(strokes=[{},dict(tilt_deg=c['tilt_measured'])],
                     searches=[search,dict(queue_length=0)]))
        self.assertEqual(self.audit.verify_mixtures(dict(cases=[item]),dict(rows=[trial])),1)
        search['descent128']['selected'] = 0
        with self.assertRaises(ValueError):
            self.audit.verify_mixtures(dict(cases=[item]),dict(rows=[trial]))
        search['selected_index'] = 0
        with self.assertRaises(AssertionError):
            self.audit.verify_mixtures(dict(cases=[item]),dict(rows=[trial]))

    def test_ordinal_thresholds_and_counts(self):
        p = np.tile([.6,.2,.05],(3,1)).tolist()
        f = dict(tilt_measured=[5.,15.,45.],tilt_prob=p,prior_tilt_prob=p)
        values = self.timing.reliability([f])
        self.assertEqual(values['exposures'],3)
        self.assertEqual([r['observed'] for r in values['events']],[3,2,1])
        p[0] = [.1,.2,.3]
        with self.assertRaises(ValueError):
            self.timing.reliability([f])

    def test_horizons_never_pool_two_overlapping_suffixes_as_independent_starts(self):
        def step(k):
            return dict(horizon=k,rotation_reference_deg=8.,rotation_after_deg=5.,
                        radius_deg=10.,radius_reference_deg=11.,tail_prob=.02,tail_reference_prob=.05,
                        contact_strokes=k)
        c = dict(split='east',case=4,windows=[dict(push=2,steps=[step(1),step(2)]),
                                            dict(push=3,steps=[step(1)])])
        one = self.audit.horizon([c],1)
        two = self.audit.horizon([c],2)
        self.assertEqual([r['index'] for r in one],[0,0])
        self.assertEqual([r['push'] for r in one],[2,3])
        self.assertTrue(two[0]['repeated'])
        self.assertEqual(self.audit.horizon([c],3),[])
