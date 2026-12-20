"""V46 audit tests with small artificial traces. No simulator is needed."""
import unittest
from unittest.mock import patch

import numpy as np
from passage_lab import score


def path(*distance_mm):
    poses = np.zeros((len(distance_mm), 3, 7))
    poses[:, :, -1] = 1.
    poses[:, 0, 0] = np.asarray(distance_mm)*.001
    return poses.tolist()


def candidate(distance_mm, *, safe=True):
    return dict(path=path(distance_mm), feasible=safe, q=.8, risk=.1, predicted_hit_mass=.5,
                body=0, policy_cost_mm=0., detour_bonus_mm=0., raw_peaks_mm=[[8.]]*5)


def example():
    p = candidate(12.)
    h = dict(stage='align', cap=2, body=0, selected=0,
             finalists=[p, candidate(7.), candidate(1., safe=False)])
    decision = dict(commands=[[0., 0., .10, 0., .32]], predicted=p['path'],
                    horizon=h, requested_hz=7.5, sigma_mm=2.)
    s = dict(stroke=1, queue_length=1, route='direct', q=.8)
    row = dict(strokes=[{}, {}], searches=[s], servo=[dict(stroke=1, ms=82.)],
               longitudinal_mm=-11., final_mm=13., peak_mm=20., success=False)
    return row, [dict(requested_hz=0.), decision]


class PassageScore(unittest.TestCase):
    def test_scheduled_layouts(self):
        self.assertEqual(score.independence(), dict(v38=36, v40=120, v42=116, v44=12, v46=116))
        with patch.object(score, '_key', return_value=1), self.assertRaisesRegex(ValueError, 'repeated'):
            score.independence()

    def test_incomplete_pair(self):
        with patch.object(score, 'read', return_value=dict(recordings=['v38-000'])):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                score.evaluate('.', 'paired', 'low')

    def test_common_probe_and_single_sparse_frame(self):
        row, plans = example()
        score._diagnose(row, plans, 'full', np.zeros(2))
        self.assertEqual(row['servo'][0]['hz'], 7.5)
        self.assertEqual(row['shortfall_mm'], 11.)
        self.assertEqual(row['first_route'], 'direct')
        self.assertTrue(row['goal_only'])
        self.assertIsNone(row['last_chance'])
        s = row['searches'][0]
        self.assertAlmostEqual(s['best_reviewed_mm'], 7.)
        self.assertEqual(s['reviewed_paths'], 2)
        self.assertEqual(score._rates({}, [row])['7.5']['over_period'], 0)
        self.assertEqual(score._diagnostics([row])['reachability']['mean_first_q'], .8)
        with self.assertRaisesRegex(ValueError, 'camera rate'):
            score._diagnose(row, plans, 'fixed', np.zeros(2))
        plans[1]['requested_hz'] = 15.
        score._diagnose(row, plans, 'fixed', np.zeros(2))
        self.assertEqual(score._rates({}, [row])['15.0']['over_period'], 1)

    def test_ablation_checks_every_finalist(self):
        for mode, key, value in [('direct', 'body', 2), ('direct', 'detour_bonus_mm', 1.),
                                 ('novalue', 'policy_cost_mm', .01), ('full', 'q', 1.01)]:
            row, plans = example()
            plans[1]['horizon']['finalists'][-1][key] = value
            with self.subTest(mode=mode, key=key), self.assertRaises(ValueError):
                score._diagnose(row, plans, mode, np.zeros(2))

    def test_last_stroke_categories(self):
        data = [dict(predicted_mm=12., best_reviewed_mm=11., measured_mm=9., q=.2),
                dict(predicted_mm=11., best_reviewed_mm=10., measured_mm=12., q=.4),
                dict(predicted_mm=10., best_reviewed_mm=8., measured_mm=12., q=.8), None]
        summary = score._last_summary([dict(last_chance=q, last_rejected=q is None) for q in data])
        self.assertEqual(summary['exhausted'], 3)
        for key in ('no_reviewed_hit', 'selected_hit', 'selected_miss_with_alternative',
                    'rejected_last_search'):
            self.assertEqual(summary[key], 1)

    def test_legacy_horizon(self):
        # The first material point defines the central forecast. An accurate
        # second stroke cannot count as reaching the goal after one stroke.
        plan = dict(predicted=path(21., 2.), sequence=dict(paths=[
            [path(21., 2.)]+[path(5., 5.)]*4, [path(16., 8.)]*5]))
        result = score._forecast(plan, np.zeros(2))
        self.assertAlmostEqual(result['best_reviewed_mm'], 16.)
        self.assertAlmostEqual(result['predicted_mm'], 21.)

    def test_unequal_stroke_counts_and_missing_contacts(self):
        def step(t, angle, collision):
            return dict(planning_ms=t, target_error_deg=angle, consecutive=collision, queue_length=1)
        rows = [dict(shortfall_mm=10., searches=[step(10., 12., True), step(50., 6., False)]),
                dict(shortfall_mm=11., searches=[step(120., 3., False)]),
                dict(shortfall_mm=0., searches=[])]
        draws = np.array([[1, 0], [1, 1], [2, 2]])
        values = score._pooled(rows, draws)
        np.testing.assert_allclose(values['shortfall_mm'], [10.5, 11., 0.])
        np.testing.assert_allclose(values['undershoot_rate'], [.5, 1., 0.])
        np.testing.assert_allclose(values['forecast_deg'], [7., 3., np.nan])
        np.testing.assert_allclose(values['consecutive_deg'], [12., np.nan, np.nan])
        np.testing.assert_allclose(values['search_p95_ms'], [113., 120., np.nan])
        self.assertIsNone(score._interval(values['consecutive_deg']))
        self.assertFalse(score.timing([150.])['p95_under_150_ms'])


if __name__ == '__main__':
    unittest.main()
