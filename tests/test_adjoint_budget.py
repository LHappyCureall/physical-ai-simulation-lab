"""V30 deadline and same-observation comparisons. No Kit, CUDA or model calls."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from adjoint_lab import budget


CMD = [.32, 0., .41, 0., .4]


def _plan(h, ms, adjoint=True, accept=True):
    cmd = [.32, 0., .413, .004, .4]
    queues = [[CMD]*h, [cmd]*h]
    selected = int(accept)
    costs = [.030, .028 if accept else .035]
    beam = dict(mode='joint', selected=selected, queues=queues, joint_m=costs, target_m=[.018, .010],
                cvar_m=[.017, .022], slack_m=[0., .002])
    result = dict(commands=queues[selected], planning_ms=ms, coupled=beam)
    if adjoint:
        result['optimization'] = dict(base_count=1, steps=[.5], accepted=accept, incumbent=0,
                                      gain_m=costs[0]-costs[selected])
    return result


def _trial(path, **kwargs):
    mode, i = path.stem.split('-')
    i = int(i)
    low = path.parent.name == 'low'
    adjoint = mode == 'adjoint'
    plans = [dict(commands=[CMD], planning_ms=25000.), _plan(2, 500. if low else 1000., adjoint, low)]
    if i == 0:
        plans.append(dict(commands=[], planning_ms=.1))
    else:
        plans.append(_plan(1, 2000., adjoint))
    return json.dumps(dict(split=path.parent.name, case=i, mode=mode, plans=plans,
                           actions=[p['commands'][0] for p in plans if p['commands']],
                           status='planner stop' if i == 0 else 'budget'))


class DeadlineTests(unittest.TestCase):
    def test_empirical_inclusive_thresholds_empty_groups_and_invalid_timing(self):
        result = budget._timing([500., 1000., 2000., 2001.])
        self.assertEqual(result['hits'], {'0.5': 1, '1.0': 2, '2.0': 3})
        self.assertEqual(result['fractions']['1.0'], .5)
        self.assertEqual(result['p50_ms'], 1500.)
        self.assertAlmostEqual(result['p95_ms'], 2000.85)
        empty = budget._timing([])
        self.assertIsNone(empty['p50_ms'])
        self.assertIsNone(empty['fractions']['1.0'])
        for ms in (-1., 0., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                budget._timing([ms])

    def test_pool_only_postprobe_searches_and_include_declines(self):
        with patch.object(Path, 'read_text', autospec=True, side_effect=_trial) as read:
            scores = budget.evaluate('mock')
        self.assertEqual(read.call_count, 48)
        for mode in budget.MODES:
            data = scores[mode]
            self.assertEqual(data['pooled']['searches'], 22)
            self.assertEqual(data['by_horizon']['1']['searches'], 10)
            self.assertEqual(data['by_horizon']['2']['p50_ms'], 750.)
            self.assertEqual(data['pooled']['fractions']['1.0'], 12/22)
        all_rows = scores['refinement']['all']
        accepted = scores['refinement']['accepted_only']
        self.assertEqual(all_rows['searches'], 22)
        self.assertEqual(accepted['searches'], 16)
        self.assertEqual(all_rows['changed_endpoint'], 16)
        self.assertEqual(all_rows['changed_push'], 16)
        self.assertAlmostEqual(accepted['mean_end_xy_change_mm'], 5.)
        self.assertEqual(all_rows['higher_cvar'], 16)
        self.assertAlmostEqual(accepted['mean_gain_mm'], 2.)
        self.assertAlmostEqual(accepted['incumbent']['slack_mm'], 0.)
        self.assertAlmostEqual(accepted['selected']['slack_mm'], 2.)
        self.assertAlmostEqual(all_rows['mean_gain_mm'], 32/22)
        json.dumps(scores, allow_nan=False)

    def test_continuation_only_change_does_not_count_as_changed_first_stroke(self):
        plan = _plan(2, 800.)
        plan['commands'][0] = CMD
        values = budget._describe([budget._comparison(plan)])
        self.assertEqual((values['accepted'], values['changed_push'], values['changed_endpoint']), (1, 0, 0))
        self.assertIsNone(budget._describe([])['mean_gain_mm'])

    def test_inconsistent_selection_and_missing_search_fail(self):
        plan = _plan(1, 900.)
        plan['optimization']['accepted'] = False
        with self.assertRaises(ValueError):
            budget._comparison(plan)
        plan = _plan(1, 900.)
        plan['optimization']['gain_m'] = .003
        with self.assertRaises(AssertionError):
            budget._comparison(plan)
        log = json.loads(_trial(Path('low/gpu-000.json')))
        del log['plans'][1]['coupled']
        with self.assertRaises(ValueError):
            list(budget._searches(log, 'gpu'))


if __name__ == '__main__':
    unittest.main()
