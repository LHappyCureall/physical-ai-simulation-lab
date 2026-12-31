"""V164. One causal restart per complete path and an audit of the actual request."""
from unittest import TestCase

import numpy as np

from evidence_lab.spin_refresh import adaptive, detection, first_restart


class Refresh(TestCase):
    def test_first_alarm_precedes_observation_and_ignores_future(self):
        risk = np.array([[.6, .8, .9], [.49, .5, .9], [.3, .2, .7], [.1, .2, .3]])
        np.testing.assert_array_equal(first_restart(risk, .5), [1, 2, 3, 0])
        risk[0, 1:] = 0.
        risk[1, 2] = 0.
        np.testing.assert_array_equal(first_restart(risk, .5), [1, 2, 3, 0])
        for invalid in (np.zeros((2, 4)), np.array([[0., 0., np.nan]]), np.array([[1.1, 0., 0.]])):
            with self.assertRaises(ValueError):
                first_restart(invalid, .5)

    def test_precision_recall_and_query_rate_use_different_denominators(self):
        seen = np.array([True, True, True, False, False])
        diag = detection(seen, np.array([.55, .1, .4, .52, .2]), .5)
        self.assertEqual(diag['requests'], 2)
        self.assertEqual(diag['captured'], 1)
        self.assertAlmostEqual(diag['request_rate'], 2/5)
        self.assertAlmostEqual(diag['precision'], 1/2)
        self.assertAlmostEqual(diag['recall'], 1/3)

    def test_include_untriggered_and_regressed_endpoints(self):
        cases = [dict(split=name, case=i) for i, name in enumerate(['low', 'low', 'high', 'high'])]
        draws = np.array([[0, 1, 2, 3], [0, 0, 3, 3]])
        # Row 0 worsens, row 1 receives no observation, row 3 restarts late.
        error = np.array([[10., 20., 5., 0.], [12., 0., 3., 1.], [30., 6., 2., 1.]])
        scores = np.array([[.9, .9, .9], [.1, .1, .1], [.4, .3, .8]])
        result = adaptive(cases, draws, [0, 1, 3], error, scores, .5)
        self.assertEqual(result['counts_by_start'], [1, 1, 0, 1])
        self.assertAlmostEqual(result['coverage'], 2/3)
        self.assertEqual([r['restart_after'] for r in result['rows']], [2, None, 4])
        self.assertEqual(result['worsened'], 1)
        self.assertEqual(result['improved'], 1)
        self.assertAlmostEqual(result['open_vs_adaptive']['second'], (20+12+1)/3)
        self.assertAlmostEqual(result['matched_random_vs_adaptive']['first'], (15+6+1)/3)
        with self.assertRaises(ValueError):
            adaptive(cases, draws, [0, 0, 3], error, scores, .5)

    def test_empty_and_no_request_layouts(self):
        draws = np.zeros((5, 1), dtype=int)
        self.assertEqual(adaptive([], draws, [], [], [], .5)['layouts'], 0)
        result = adaptive([dict(split='low', case=0)], draws, [0], np.ones((1, 4)), np.zeros((1, 3)), .5)
        self.assertIsNone(result['triggered_only'])
        self.assertEqual(result['open_vs_adaptive']['first'], result['open_vs_adaptive']['second'])

    def test_verify_preflight_and_camera_flags(self):
        from evidence_lab.spin_rollout import verify_hypotheses
        live = dict(angular_mass=[.25, .25, .50], angular_peak=[-.20, .01, .30],
                    angular_yaw_deg=[-2., 0., 8.], momentum_mean=.1025, momentum_sd=.2,
                    moment_spread_deg=4., reverse_prob=.2, switch_prob=0., angular_update_deg=1.5,
                    visual_spread_deg=.73, refresh_requested=True, refresh_score=.73)
        plan = dict(horizon=dict(selected=1), descent128=dict(selected=1, rows=[None, live]))
        events = [dict(refresh_requested=True, extra_frame=x) for x in (False, True, False)]
        self.assertEqual(verify_hypotheses(plan, live, events), 1)
        with self.assertRaises(AssertionError):
            verify_hypotheses(plan, dict(live, refresh_score=.55), events)
        with self.assertRaises(ValueError):
            verify_hypotheses(plan, dict(live, refresh_requested=False), events)
        events[1]['refresh_requested'] = False
        with self.assertRaises(ValueError):
            verify_hypotheses(plan, live, events)

    def test_duplicate_layout_rejected(self):
        from evidence_lab.spin_rollout import verify_cases
        study = dict(cases=[dict(split=s, case=i, v148={}, full={})
                            for s in ('low', 'high', 'west', 'east') for i in range(27)])
        verify_cases(study)
        study['cases'][-1] = study['cases'][0]
        with self.assertRaises(ValueError):
            verify_cases(study)
