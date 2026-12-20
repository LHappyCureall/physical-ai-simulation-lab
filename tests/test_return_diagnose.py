"""Audit the signed axial residual and exclusive failure categories."""
import unittest

import numpy as np

from return_lab import diagnose


class Diagnosis(unittest.TestCase):
    def test_signed_projection_ignores_transverse_error(self):
        path = np.array([[.4,.2],[.43,.24],[.49,.19],[.52,.22]])
        np.testing.assert_allclose(diagnose.signed_shortfall(path,np.array([.5,.2])),
                                   [100.,70.,10.,-20.])

    def test_breach_precedes_early_stop_classification(self):
        row = dict(success=False, peak_mm=20.00001, strokes=[{}],
                   stop_reason='no verified trajectory within drift limit')
        self.assertEqual(diagnose.classify(row),'breach')
        row.update(peak_mm=20.)
        self.assertEqual(diagnose.classify(row),'search_stop')
        row.update(strokes=[{}]*5, last_chance=dict(best_reviewed_mm=10.,predicted_mm=10.1))
        self.assertEqual(diagnose.classify(row),'passed_over_hit')
        row['last_chance']['predicted_mm']=10.
        self.assertEqual(diagnose.classify(row),'miss_after_predicted_hit')

    def test_no_actions_drop_out_of_post_stop_estimate(self):
        hold = dict(category='search_stop',short=True,pushes=1,axial_mm=[100.,60.],
                    gain=None,inferred=None)
        move = dict(category='pass',short=False,pushes=2,axial_mm=[120.,70.,-2.],
                    gain=1.,inferred=.42,friction=.48)
        info = diagnose.describe([dict(full=hold),dict(full=move)],'full')
        self.assertEqual(info['gain_count'],1)
        self.assertAlmostEqual(info['mean_absolute_mu_error'], .06)
        self.assertEqual(info['mean_positive_shortfall_mm'],[110.,65.,30.,30.,30.,30.])
