"""Check the distinction between physical sign classes and large orientation errors."""
from unittest import TestCase,skipIf

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires the V98 prediction stack')
class DirectionEvidence(TestCase):
    def setUp(self):
        from vector_lab.spin_modes import stats
        self.stats = stats
        self.draws = np.array([[0,1],[1,0],[0,0],[1,1]])
        self.row = dict(index=0,measured=.02,positive_prob=.8,v98_peak=-.3,positive=.13,
                        negative=-.05,closure_si=0.,v98_mse=1.,v102_mse=4.,
                        errors=dict(v98=31.,v102=30.,hard=28.,equal=32.,label_assisted=28.))

    def test_noise_and_boundaries(self):
        a = self.row
        b = dict(a,index=1,measured=-.01)
        result = self.stats([a,b],self.draws)
        self.assertEqual((result['windows'],result['resolved']),(2,1))
        self.assertEqual((result['wrong_v98'],result['wrong_v102']),(1,0))
        self.assertEqual(result['extreme'],0)
        self.assertAlmostEqual(result['brier']['second'],.04)
        self.assertEqual(result['profile_rmse']['second'],2.)
        self.assertEqual(result['alternatives']['equal']['gain_ci95'],[2.,2.])

    def test_sign_flip_and_extreme_error(self):
        row = dict(self.row,index=1,measured=-.1,errors=dict(self.row['errors'],v102=30.01))
        s = self.stats([self.row,row],self.draws)
        self.assertEqual(s['regressed'],1)
        self.assertEqual(s['improved'],1)
        self.assertEqual(s['extreme_wrong'],1)
        self.assertEqual(s['confidence'][2]['wrong'],1)

    def test_no_resolved_direction(self):
        q = self.stats([dict(self.row,measured=0.)],self.draws)
        self.assertEqual(q['resolved'],0)
        self.assertNotIn('misclassification',q)
        self.assertEqual(self.stats([],self.draws),dict(windows=0))

    def test_two_discrete_branches_can_both_miss(self):
        wrong = dict(self.row,errors=dict(self.row['errors'],v102=33.,best_discrete=35.))
        resolved = dict(self.row,index=1,errors=dict(self.row['errors'],v102=35.,best_discrete=9.))
        x = self.stats([wrong,resolved],self.draws)
        self.assertEqual(x['oracle'],dict(extreme=1,below_ten=1,still_extreme=1,mixture_better=1))

    def test_late_peak_retains_orientation_and_direction(self):
        late = dict(self.row,index=1,samples=2,v98_mse=None,v102_mse=None)
        x = self.stats([late,self.row],self.draws)
        self.assertEqual((x['windows'],x['profiles'],x['resolved']),(2,1,2))
        self.assertEqual(x['incomplete'],[dict(index=1,samples=2)])
        self.assertEqual(x['profile_rmse']['second'],2.)
        self.assertIsNone(self.stats([late],self.draws)['profile_rmse'])

    def test_late_peak_never_borrows_the_following_stroke(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from vector_lab.spin_modes import traces
        with TemporaryDirectory() as tmp:
            stem = Path(tmp)/'trial'
            stem.with_suffix('.json').write_text('{"properties":{"inertias_kg_m2":[[1,0,0,0,1,0,0,0,1]]}}')
            frames = np.zeros((61,1,13))
            frames[:,:,6] = 1.
            frames[28:31,0,12] = [1.,.5,-3.]
            np.savez(stem.with_suffix('.npz'),state=frames,ticks=[0,30,60],hz=240)
            first,second = traces(stem)
            np.testing.assert_array_equal(first[:2],[1.,.5])
            self.assertTrue(np.isnan(first[2:]).all())
            self.assertEqual(second[0],-3.)
            self.assertTrue(np.isfinite(second).all())

    def test_restarting_holds_the_endpoint_fixed(self):
        from vector_lab.spin_audit import refresh
        windows = [dict(push=j+2,steps=[dict(rotation_after_deg=q) for q in [0.]*(3-j)+[x]])
                   for j,x in enumerate([50.,20.,10.,3.])]
        cases = [dict(split='low',case=0,windows=windows),dict(windows=[])]
        d = refresh(cases,self.draws)
        self.assertEqual(d['layouts'],1)
        self.assertEqual([r['mean_deg'] for r in d['by_start']],[50.,20.,10.,3.])
        self.assertEqual(d['by_start'][3]['gain_ci95'],[47.,47.])
        windows[0]['steps'].pop()
        with self.assertRaises(ValueError):
            refresh(cases,self.draws)

    def test_nonphysical_branch(self):
        for bad in (dict(positive=0.),dict(negative=.001),dict(positive_prob=1.1)):
            with self.assertRaises(ValueError):
                self.stats([dict(self.row,**bad)],self.draws)
