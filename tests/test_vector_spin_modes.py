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

    def test_nonphysical_branch(self):
        for bad in (dict(positive=0.),dict(negative=.001),dict(positive_prob=1.1)):
            with self.assertRaises(ValueError):
                self.stats([dict(self.row,**bad)],self.draws)
