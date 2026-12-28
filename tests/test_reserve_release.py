"""Physical phase conventions and trace export tested against the qualification panel."""
import unittest

import numpy as np

from reserve_lab import release,robot


class ReleaseAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = release.audit(block='gate')

    def test_qualification_frames(self):
        q = self.panel
        self.assertEqual(len(q['cases']),12)
        self.assertEqual(q['summary']['v112']['release_frames'],0)
        updated = q['summary']['full']
        self.assertEqual(updated['guarded'],updated['calls'])
        self.assertGreater(updated['release_frames'],0)
        self.assertGreater(updated['release_changed_actions'],0)
        self.assertGreater(updated['release_frames'],updated['release_both_visible'])

    def test_tilt_ignores_yaw_and_quaternion_sign(self):
        q = np.array([[0.,0.,1.,0.],[.5,-.5,.5,.5],[0.,1.,0.,0.]])
        for sign in (-1.,1.):
            np.testing.assert_allclose(release.tilt(sign*q),[0.,90.,180.])
        with self.assertRaises(ValueError):
            release.tilt(np.zeros((1,4)))

    def test_curves(self):
        for r in self.panel['cases']:
            for mode in ('v112','full'):
                for q in r[mode]['steps']:
                    self.assertEqual(len(q['curve']),q['end']-q['start']+1)
                    self.assertLess(q['start'],0)
                    self.assertGreater(q['end'],0)
                    lift = max(max(v) for v in q['curve'][1-q['start']:])
                    self.assertAlmostEqual(lift,q['lift_mm'],delta=.00051)
                    self.assertLessEqual(max(q['push_mm'],q['lift_mm']),q['peak_mm'])
                    if q['first_crossing'] is not None:
                        self.assertGreater(q['peak_mm'],20.)
                    offsets = [f['t'] for f in q['frames']]
                    self.assertTrue(all(q['start']<=t<q['end'] for t in offsets))
                    if offsets:
                        self.assertEqual(offsets[0],q['start']+48)
                        self.assertTrue(all((b-a)*q['hz']==240 for a,b in zip(offsets,offsets[1:])))

    def test_summary(self):
        for key in ('v112','full'):
            group = self.panel['summary'][key]
            actual = sum(float(r[key]['peak_mm'])>20. for r in self.panel['cases'])
            self.assertEqual(sum(group['crossings'].values()),actual)
            self.assertEqual(sum(group['rates'].values()),group['calls'])
            self.assertEqual(group['calls'],sum(len(r[key]['steps'])-1 for r in self.panel['cases']))

    def test_overlapping_start_fails(self):
        cases = [{'full':dict(peak_mm=21.,steps=[dict(first_crossing=4,end=8),
                                                     dict(first_crossing=4,end=8,frames=[],
                                                          guarded=True,hz=15.,growth_mm=0.)])}]
        with self.assertRaisesRegex(ValueError,'Breach accounting'):
            release.measure(cases,'full')
