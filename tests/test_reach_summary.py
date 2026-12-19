"""Check the paired success and failure accounting without simulator access."""
import unittest

from reach_lab.audit import outcome, success, summarize


def trial(miss, prior, final, candidates, chosen, screened):
    end = dict(feasible=candidates, chosen_hit=chosen, nominal_hits=screened)
    return dict(strokes=3, max_endpoint_mm=max(prior, final), final_mm=miss,
                sensors=[dict(neighbor_endpoint_mm=x) for x in (0., prior)]
                        +[dict(neighbor_endpoint_mm=final, reach=end)])


class Diagnosis(unittest.TestCase):
    def test_joint_boundary_and_irreversible_prior_breach(self):
        row = trial(10., 20., 20., 0, False, 0)
        self.assertTrue(success(row))
        self.assertEqual(outcome(row), 'success')
        self.assertEqual(outcome(trial(2., 21., 3., 1, True, 1)), 'prior_breach')

    def test_counterfactuals_are_not_counted_as_executed_hits(self):
        for fields, label in [((0, False, 0), 'no_reviewed_hit'), ((0, False, 2), 'filtered_hit'),
                              ((1, False, 2), 'ranking_miss'), ((1, True, 1), 'execution_miss')]:
            row = trial(11., 0., 3., *fields)
            self.assertFalse(success(row))
            self.assertEqual(outcome(row), label)

    def test_missing_cases_fail(self):
        with self.assertRaises(ValueError):
            summarize({'robot': dict(cases=[])})
