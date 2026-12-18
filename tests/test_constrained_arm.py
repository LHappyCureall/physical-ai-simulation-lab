"""V20 hidden-property checks using synthetic observations and planner outputs."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from constrained_lab import arm_score as score
from constrained_lab.robot import MODES, arm_layout, robot
from object_lab.protocol import POOL
from unified_lab.shapes import catalog, offsets


CMD = np.array([.34, .01, .45, .03, .34])
PROPS = np.array([[.2, .31], [.22, .24], [.25, .37]])


class ConstrainedArmTests(unittest.TestCase):
    def test_disjoint_layouts_permutation_and_masses(self):
        unique = set()
        panels = {}
        for split, count, mu in [('dev', 3, .273), ('low', 6, .137), ('high', 6, .507)]:
            rows = robot(split)
            self.assertEqual(len(rows), count)
            for row, other in zip(rows, robot(split)):
                for actual, repeat in zip(row, other):
                    np.testing.assert_array_equal(actual, repeat)
                s, goal, props = row
                self.assertEqual(s.shape, (3, 7))
                self.assertGreater(goal[0], s[0, 0]+.1)
                self.assertEqual(props[0, 1], mu)
                unique.add(s.tobytes())
            panels[split] = np.array([p[0, 0] for _, _, p in rows])
            self.assertEqual(len(set(panels[split])), count)
            for g in arm_layout(split):
                self.assertFalse(any(np.array_equal(offsets(catalog()[i]), g) for i in POOL))
        self.assertEqual(len(unique), 15)
        np.testing.assert_array_equal(sorted(panels['low']), sorted(panels['high']))
        self.assertFalse(np.array_equal(panels['low'], panels['high']))
        for a, b in zip(arm_layout('low'), arm_layout('high')):
            np.testing.assert_array_equal(a, b)

    def test_single_probe_and_two_followups_use_only_past_strokes(self):
        rgb = np.arange(4)
        poses = [np.full((3, 7), float(t)) for t in rgb]
        goal = np.array([.578, .008])
        proposals = [dict(commands=[CMD]), dict(commands=[CMD+.01, CMD+.02]), dict(commands=[CMD+.02])]
        impulses = [.12, .31, .07]
        for mode in MODES:
            with patch.object(score, 'estimate', side_effect=poses), patch.object(
                    score, '_planner', side_effect=proposals) as planner:
                _, _, actions, status = score._replay(rgb, rgb, None, None, goal, mode, None, (), impulses)
            self.assertEqual(status, 'budget')
            np.testing.assert_array_equal(actions, [CMD, CMD+.01, CMD+.02])
            for k, call in enumerate(planner.call_args_list):
                pose, target, remaining, model, cells, policy, history = call.args
                np.testing.assert_array_equal(pose, poses[k])
                self.assertEqual((remaining, model, cells, policy, len(history)), (3-k, None, (), mode, k))
                for i, (before, command, after, impulse) in enumerate(history):
                    np.testing.assert_array_equal(before, poses[i])
                    np.testing.assert_array_equal(command, actions[i])
                    np.testing.assert_array_equal(after, poses[i+1])
                    self.assertEqual(impulse, impulses[i])

    def test_optional_metadata_cannot_be_forged(self):
        decision = dict(commands=[], retained=True, hypotheses=[.6, .4], probe_gain=.18)
        score._check_plan(decision, dict(decision))
        for key, value in [('retained', 1), ('retained', False), ('probe_gain', .12),
                           ('hypotheses', [.4, .6]), ('hypotheses', [[.6, .4]])]:
            with self.assertRaises((AssertionError, ValueError)):
                score._check_plan(decision, dict(decision, **{key: value}))
        for key in ('retained', 'probe_gain', 'hypotheses'):
            with self.assertRaises(ValueError):
                score._check_plan(decision, {k: v for k, v in decision.items() if k != key})

    def test_update_timing_and_retention(self):
        plans = [
            dict(commands=[CMD], estimated_mass=.33, estimated_friction=.1, probe_gain=1.2),
            dict(commands=[CMD+.01, CMD+.02], estimated_mass=.15, estimated_friction=.23),
            dict(commands=[CMD+.02], estimated_mass=.19, estimated_friction=.29, retained=True)]
        d = score._updates(plans, PROPS)
        self.assertAlmostEqual(d['mass_error_kg'], .05)
        self.assertAlmostEqual(d['friction_error'], .08)
        self.assertAlmostEqual(d['after_second']['mass_error_kg'], .01)
        self.assertAlmostEqual(d['after_second']['friction_error'], .02)
        self.assertEqual(d['retained'], 1)
        self.assertEqual(d['retention_checks'], 1)
        self.assertEqual(d['incumbent_compared'], 1)
        self.assertEqual(d['incumbent_retained'], 1)
        self.assertEqual(d['probe_gain'], 1.2)
        self.assertIsNone(score._updates(plans[:2], PROPS)['after_second']['mass_error_kg'])

    def test_pool_recomputes_all_six_pairs_and_keeps_early_stops(self):
        cohorts = {}
        for split, valid, mean in [('low', 12, 4.), ('high', 24, 1.)]:
            records = []
            for i in range(6):
                results = {m: dict(final_mm=i+10.-j, status='planner stop', planner_calls=1, sensors=[],
                                   changed_vs_initial=0, **score._updates([], PROPS))
                           for j, m in enumerate(MODES)}
                actions = {m: np.empty((0, 5)) for m in MODES}
                paired = {f'{a}_vs_{b}': score._pair(a, b, results, actions) for a, b in score.COMPARISONS}
                records.append(dict(case=i, paired=paired, **results))
            vision = dict(valid=valid, total=30, mean_xyz_mm=mean, max_xyz_mm=mean+1,
                          mean_angle_deg=mean, max_angle_deg=mean+1)
            cohorts[split] = score._summarize(split, 'same', 'scan', {}, records, vision)
        both = score._combine(cohorts)
        self.assertEqual(len(both['paired']), 6)
        self.assertEqual(both['paired']['legacy_vs_guard']['wins'], 12)
        self.assertEqual(both['paired']['legacy_vs_guard']['improvement_mm'], 3.)
        self.assertEqual(both['paired']['legacy_vs_guard']['comparable_first'], 0)
        self.assertEqual(both['guard']['stopped'], 12)
        self.assertEqual(both['legacy']['after_second']['mass_estimates'], 0)
        self.assertEqual(both['cases'][6]['source_case'], 0)
        self.assertEqual(both['cases'][6]['split'], 'high')
        self.assertEqual(both['vision']['mean_xyz_mm'], 2.)
        self.assertEqual(both['vision']['max_angle_deg'], 5.)
        json.dumps(both, allow_nan=False)
        cohorts['high']['model_sha256'] = 'different'
        with self.assertRaises(ValueError):
            score._combine(cohorts)


if __name__ == '__main__':
    unittest.main()
