"""V48 paired audits on short synthetic traces without rendering."""
import unittest
from unittest.mock import patch

import numpy as np

from refine_lab.score_metrics import timing
from return_lab import score


def milestone(n, k, *, peak=20., miss=12., searched=True):
    goal = np.zeros(2)
    poses = np.array([[0., -.14]]+[[.003, -miss/1000.]]*n)
    plans = [{} for _ in range(n+1)]
    if k <= n and searched:
        def finalist(m, safe):
            path = np.zeros((2, 3, 7))
            path[:, 0, 1] = [.040, m/1000.]
            return dict(path=path.tolist(), q=.4, feasible=safe)
        plans[k] = dict(horizon=dict(finalists=[finalist(9., True), finalist(1., False),
                                               finalist(15., True)], selected=2))
    row = dict(strokes=[dict(cumulative_peak_mm=peak) for _ in range(n)])
    return score._checkpoint(row, plans, poses, goal, k)


class ReturnScore(unittest.TestCase):
    def test_layouts_and_seeds(self):
        self.assertEqual(sum(score.independence().values()), 516)
        for block, seed, count in [('paired', 48062, 52), ('ablate', 48072, 6)]:
            _, splits, source = score.robot.protocol(block)
            self.assertEqual([splits[g][0] for g in ('low', 'high')], [seed, seed+1])
            self.assertEqual(len(source('low')), count)
        with patch.object(score.previous, '_key', return_value=0), self.assertRaisesRegex(ValueError, 'repeated'):
            score.independence()

    def test_malformed_manifest(self):
        with patch.object(score.previous, 'read', return_value=dict(recordings=['v46-000'])):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                score.evaluate('.', 'paired', 'low')

    def test_interventions(self):
        h = dict(back_enabled=True, branch_enabled=False, adapt=.5,
                 finalists=[dict(backward_mm=1., policy_cost_mm=-2., detour_bonus_mm=0.)])
        # Training on the executed subset still allows a signed policy cost.
        score._intervention(h, 'nobranch', .355)
        with self.assertRaises(ValueError):
            score._intervention(h, 'nobranch', .477)
        with self.assertRaises(ValueError):
            score._intervention(h, 'v46', .355)
        h.update(branch_enabled=True)
        with self.assertRaises(ValueError):
            score._intervention(h, 'nobranch', .355)
        with self.assertRaises(ValueError):
            score._intervention(h, 'noadapt', .355)
        h.update(adapt=0.)
        score._intervention(h, 'noadapt', .355)
        h.update(back_enabled=False)
        with self.assertRaises(ValueError):
            score._intervention(h, 'noback', .187)
        h['finalists'][0]['backward_mm'] = 0.
        score._intervention(h, 'noback', .187)
        h['finalists'].append(dict(backward_mm=np.nan))
        with self.assertRaises(ValueError):
            score._intervention(h, 'noback', .187)

    def test_terminal_queue_and_signed_progress(self):
        s = milestone(5, 3)
        self.assertTrue(s['executed'])
        self.assertTrue(s['searched'])
        self.assertAlmostEqual(s['best_queue_mm'], 9.)
        self.assertAlmostEqual(s['selected_queue_mm'], 15.)
        self.assertAlmostEqual(s['shortfall_mm'], 12.)
        self.assertTrue(s['short_over_10'])
        self.assertFalse(milestone(5, 3, miss=10.)['short_over_10'])
        self.assertEqual(milestone(5, 3, miss=-11.)['shortfall_mm'], 0.)

    def test_early_stop_preserves_layout_denominator(self):
        stopped = milestone(2, 4)
        self.assertFalse(stopped['executed'])
        self.assertFalse(stopped['searched'])
        self.assertIsNone(stopped['best_queue_mm'])
        observed = (stopped, milestone(4, 4, peak=21.), milestone(5, 4),
                    milestone(4, 4, miss=5., searched=False))
        rows = [dict(after={'4': s}, success=i >= 2) for i, s in enumerate(observed)]
        info = score._progress(rows, 4)
        self.assertEqual(info['trials'], 4)
        self.assertEqual(info['executed'], 3)
        self.assertEqual(info['passed'], 1)
        self.assertEqual(info['breached'], 1)
        self.assertEqual(info['short_over_10_mm'], 3)
        self.assertEqual(info['pending']['trials'], 1)
        self.assertEqual(info['pending']['any_reviewed_hit'], 1)
        self.assertEqual(info['pending']['selected_hit'], 0)
        self.assertEqual(info['pending']['successes_from_short'], 1)

    def test_exact_thresholds(self):
        full = dict(trials=104, successes=57, search=timing([120.]))
        score._deadline(full['search'], [120.])
        self.assertFalse(score._targets(full)['at_least_55_percent'])
        self.assertFalse(score._targets(full)['search_p95_under_120_ms'])
        self.assertEqual(full['search']['at_least_120_ms'], 1)
        full.update(successes=58, search=timing([119.99]))
        score._deadline(full['search'], [119.99])
        self.assertTrue(score._targets(full)['at_least_55_percent'])
        self.assertTrue(score._targets(full)['search_p95_under_120_ms'])
        empty = timing([])
        score._deadline(empty, [])
        self.assertIsNone(empty['p95_under_120_ms'])


if __name__ == '__main__':
    unittest.main()
