"""Test the V72 roster, controller interventions and conditional open-loop audit."""
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cycle_lab import robot, score, score_report, score_replay, score_rollout
from cycle_lab.score_protocol import DESIGN, FAMILIES, call_types, orientation_targets, roster, targets, verify_cases
from pose_lab.geometry import CELL
from refine_lab.score_metrics import indices


def forecast(delta):
    poses = np.zeros((len(delta), 3, 7))
    poses[..., 6] = 1.
    after = poses.copy()
    after[:, 0, 3:] = Rotation.from_euler('z', delta).as_quat()
    return dict(unrotated=poses.tolist(), yaw_delta=delta, path=after.tolist(), fork_cost_m=0., world_cost_m=.0012, cost_m=.010,
                budget_cost_m=0., reach_cost_m=0., policy_cost_delta_m=0., commands=[[1., 2., 3., 4., .4]]*len(delta))


class TestCycleScore(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(sum(robot.independence().values()), 1478)
        self.assertEqual(len(roster('qualify')), 12)
        self.assertEqual(len(roster('paired')), 108)
        self.assertEqual(len(roster('ablate')), 12)
        for i, s in enumerate(FAMILIES):
            observed = [x[::-1] for x in robot.arm_layout(s)]
            stats = score.scene(observed, 'paired', s)
            self.assertEqual(stats['footprint_ids'][0], 83+i)
            self.assertEqual(stats['hausdorff_mm'], [0., 0., 0.])
            with self.assertRaises(ValueError):
                score.scene(observed, 'paired', FAMILIES[i-1])

    def test_resets_are_disjoint(self):
        # The separating axis test uses each square's actual axes.
        for block in (*robot.ADAPT, *robot.QUALIFY, *robot.BLOCKS):
            _, groups, source = robot.protocol(block)
            for s in groups:
                tiles = robot.arm_layout(s, block)
                for i, (pose, _, _) in enumerate(source(s)):
                    axes = Rotation.from_quat(pose[:, 3:]).as_matrix()[:, :2, :2]
                    xy = [c@r.T+p[:2] for c, r, p in zip(tiles, axes, pose)]
                    for a, b in combinations(range(3), 2):
                        basis = np.hstack([axes[a], axes[b]])
                        distance = np.abs((xy[a][:, None]-xy[b][None])@basis)
                        width = sum(np.abs(axes[j].T@basis).sum(0) for j in (a, b))*CELL/2
                        self.assertTrue((distance >= width).any(axis=2).all(), (block, s, i, a, b))

    def test_replay_coverage(self):
        jobs = list(score_replay.jobs(Path('.')))
        sizes = [(b, s, len(m)*len(list(rows))) for _, b, s, m, rows in jobs]
        self.assertEqual(sizes, [(b, s, n) for b, n in [('paired', 54), ('ablate', 15)] for s in FAMILIES])
        self.assertEqual(sum(n for _, _, n in sizes), 276)
        for args in [('qualify', 'east', 0), ('qualify', 'high', 6), ('ablate', 'east', 3), ('paired', 'low', 0, 'nogen')]:
            with self.assertRaises(ValueError):
                list(score_replay.jobs(Path('.'), *args))
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'), block='ablate', split='east', case=1, publish=True)

    def test_block_shape_and_resampling(self):
        def fake(src, block, s):
            return dict(cases=[dict(block=block, split=s, case=i) for i in range(DESIGN[block][1])])
        with patch.object(score, 'evaluate', side_effect=fake), patch.object(
                score, 'study', side_effect=lambda c, m: dict(layouts=len(c))):
            for block in DESIGN:
                record = score.evaluate_both(Path('.'), block)
                families, n, _ = DESIGN[block]
                self.assertEqual(tuple(record['cohorts']), families)
                rows = record['cases']
                draws = indices(rows)
                groups = np.array([r['split'] for r in rows])[draws]
                for s in families:
                    self.assertTrue(np.all((groups == s).sum(axis=1) == n))
                rows[-1] = rows[0]
                with self.assertRaises(ValueError):
                    verify_cases(record, block)


    def test_high_probe_impulse_removes_matched_pair_only_in_sensitivity(self):
        from cycle_lab.score_protocol import BASELINE, impulse_review

        def arm(hand, early, success):
            probe = dict(executed=True, hand_ns=hand, target_ns=.2, early_ns=.1 if early else 0.,
                         any_early=early, descent=early)
            return dict(probe=probe, success=success)

        rows = [dict(split='east', case=0, v46=arm(5., True, True), full=arm(.3, False, False)),
                dict(split='east', case=1, v46=arm(5.1, True, False), full=arm(.4, False, True)),
                dict(split='west', case=0, v46=arm(6., False, True), full=arm(7., True, False))]
        x = impulse_review(rows, BASELINE)
        self.assertEqual(x['retained'], 1)
        self.assertEqual(len(x['flagged']), 2)
        self.assertEqual(x['by_mode']['v46']['above_cutoff'], 2)
        self.assertEqual(x['by_mode']['v46']['above_with_early'], 1)
        self.assertEqual(x['by_mode']['v46']['retained_successes'], 1)
        self.assertEqual(x['by_mode']['full']['retained_successes'], 0)
        rows[0]['full']['probe']['early_ns'] = 1.
        with self.assertRaises(ValueError):
            impulse_review(rows, BASELINE)

    def test_inclusive_timing(self):
        row = dict(strokes=[{}, {}], planning_ms=[8., 75., 100.], status='planner stop',
                   searches=[dict(stroke=1, queue_length=2, planning_ms=75.)])
        self.assertEqual(call_types(row), [('probe', 8.), ('accepted', 75.), ('early_stop', 100.)])
        row['searches'].append(dict(stroke=2, queue_length=0, planning_ms=100.))
        self.assertEqual(call_types(row)[-1], ('rejected', 100.))
        report = score.partition([row])
        self.assertEqual(report['rejected']['at_least_100_ms'], 1)
        self.assertEqual(report['early_stop']['decisions'], 0)
        row['planning_ms'][1] += 1.
        with self.assertRaises(ValueError):
            call_types(row)
        row['planning_ms'].pop()
        with self.assertRaises(ValueError):
            call_types(row)

    def test_timing_on_lost_tracking(self):
        row = dict(strokes=[{}], planning_ms=[8.], status='lost pose', searches=[])
        self.assertEqual(call_types(row), [('probe', 8.)])
        row.update(strokes=[], planning_ms=[])
        self.assertEqual(call_types(row), [])

    def test_layout_bootstrap_retains_unequal_call_counts(self):
        rows = [dict(planning_ms=[10., 50., 90.]), dict(planning_ms=[200.])]
        draws = np.array([[0, 1], [1, 1], [0, 0]])
        np.testing.assert_allclose(score.latency(rows, draws), [183.5, 200., 90.])

    def test_deadline_and_angle_are_strict(self):
        time = dict(decisions=1, p95_ms=100., at_least_100_ms=1, p95_under_100_ms=False)
        score_report.timing([100.], time)
        with self.assertRaises(ValueError):
            score_report.timing([100.], dict(time, p95_under_100_ms=True))
        full = dict(work=dict(by_push={'5':dict(search=time)}), all_calls=time, search=time,
                    trials=108, successes=70)
        self.assertFalse(targets(full)['at_least_65_percent'])
        full.update(successes=71)
        self.assertTrue(targets(full)['at_least_65_percent'])
        self.assertFalse(targets(full)['all_calls_p95_under_100_ms'])
        self.assertIsNone(orientation_targets(dict(windows=0))['four_step_rotation_under_10_deg'])
        g = orientation_targets(dict(windows=1, rotation_deg=dict(after=10.), yaw_deg=dict(after=.2)))
        self.assertFalse(g['four_step_rotation_under_10_deg'])

    def test_level_baseline_distinguishes_tilt(self):
        poses = np.zeros((2, 7))
        poses[:, 3:] = Rotation.from_euler('ZYX', [[179., 10., 20.], [-179., 0., 0.]], degrees=True).as_quat()
        level = score_rollout.level_target(poses)
        differences = score_rollout.errors(poses, level)
        np.testing.assert_allclose(differences[:, 0], 0., atol=1.e-8)
        self.assertGreater(differences[0, 1], 10.)
        np.testing.assert_allclose(score_rollout.errors(level, level[::-1]), 2.)
        poses[:, 3:] *= -1.
        np.testing.assert_allclose(score_rollout.errors(poses, level), differences, atol=1.e-8)

    def test_world_cost_and_path(self):
        row = forecast([.10, -.06])
        row['path'][0][0][0] = .009
        row['path'][1][0][0] = .017
        projected = score.original(row, 'full')
        self.assertEqual(projected['path'], row['unrotated'])
        self.assertAlmostEqual(projected['cost_m'], .0088)
        with self.assertRaises(ValueError):
            score.original(row, 'noworld')
        row['path'][1][0][0] = .019
        with self.assertRaises(ValueError):
            score.original(row, 'full')
        row['path'][1][0][0] = .017
        row['path'][0][0][0] = .011
        with self.assertRaises(ValueError):
            score.original(row, 'full')
        row['path'][0][0][0] = -.005
        with self.assertRaises(ValueError):
            score.original(row, 'full')
        row['path'][0][0][0] = .008
        row['world_cost_m'] = .02501
        with self.assertRaises(ValueError):
            score.original(row, 'full')

    def test_intervention_guards(self):
        f = dict(forecast([0.]), world_cost_m=0.)
        score.original(f, 'noworld')
        with self.assertRaises(ValueError):
            score.original(dict(f, reach_cost_m=-.0004), 'nolearn')
        f['path'][0][1][2] += .01
        with self.assertRaises(AssertionError):
            score.original(f, 'full')
        f = forecast([-.15])
        f['yaw_delta'][0] = .04
        with self.assertRaises(AssertionError):
            score.original(f, 'full')
        f = forecast([0.])
        f['path'][0][0][3:] = Rotation.from_euler('x', .05).as_quat().tolist()
        with self.assertRaises(ValueError):
            score.original(f, 'full')

    def test_generated_candidates_have_to_be_screened(self):
        h = dict(gpu=True, generated=8, screened=32, kept=13, fork=False, rotation=True,
                 tested_children=0, learning=dict(mode='full'), finalists=[forecast([.01])])
        score.legacy([dict(horizon=h)], 'full')
        for updated in [dict(generated=9), dict(kept=-1), dict(kept=33), dict(fork=True), dict(gpu=1)]:
            with self.assertRaises(ValueError):
                score.legacy([dict(horizon=dict(h, **updated))], 'full')
        h['learning']['mode'] = 'nogen'
        with self.assertRaises(ValueError):
            score.legacy([dict(horizon=h)], 'nogen')

    def test_library_counts_disambiguate_feasibility_and_selection(self):
        f = dict(commands=[[.4, 0., .5, 0., .4]], body=0, feasible=False)
        h = dict(generated=1, kept=15, counterfactuals=2, levels=[dict(proposed=17)],
                 finalists=[f], selected=None)
        proposals = np.asarray(f['commands'])
        labels = score.library_matches(h, proposals)
        self.assertTrue(labels['library_reviewed'])
        self.assertFalse(labels['library_feasible'])
        self.assertFalse(labels['library_selected'])
        f['feasible'], h['selected'] = True, 0
        self.assertTrue(score.library_matches(h, proposals)['library_selected'])
        self.assertFalse(score.library_matches(h, proposals+1.e-8)['library_selected'])
        with self.assertRaises(ValueError):
            score.library_matches(h, [])

    def test_rollout_uses_issued_actions_and_recounts_denominators(self):
        def step(i):
            return dict(horizon=i, yaw_before_deg=i, yaw_after_deg=i, rotation_before_deg=i+2,
                        rotation_after_deg=i+1, xy_before_mm=5., xy_after_mm=4., level_deg=i+.5,
                        contact_strokes=i)
        cases = [dict(case=0, split='low', windows=[
            dict(push=k+1, matching_prefix=1, steps=[step(j) for j in range(1, 6-k)]) for k in range(1, 5)])]
        draws = np.array([[0], [0]])
        tables = {str(h): score_rollout.summary(cases, draws, h) for h in range(1, 5)}
        self.assertEqual(tables['1']['windows'], 4)
        self.assertEqual(tables['4']['windows'], 1)
        self.assertEqual(tables['4']['rotation_deg']['level_improvement'], -.5)
        data = dict(cases=[dict(case=0, split='low', full=dict(strokes=[{}]*5))])
        matched = {str(h): score_rollout.summary(cases, draws, h, complete=True) for h in range(1, 5)}
        repeated = {str(h): score_rollout.summary(cases, draws, h, repeated=True) for h in range(1, 5)}
        report = dict(cases=cases, all=tables, four_steps=matched, repeat_contact=repeated,
                      matching_prefix={'1': 4, '2': 0, '3': 0, '4': 0})
        result = score_report.check_rollout(data, 'full', report)
        self.assertEqual(result['four_step_rotation_deg'], 5.)
        self.assertEqual(matched['1']['windows'], 1)
        self.assertEqual(repeated['2']['windows'], 3)
        repeated['2']['windows'] -= 1
        with self.assertRaises(ValueError):
            score_report.check_rollout(data, 'full', report)
        repeated['2']['windows'] += 1
        report['all']['4']['rotation_deg']['after'] = 3.
        with self.assertRaises(ValueError):
            score_report.check_rollout(data, 'full', report)
        with self.assertRaises(ValueError):
            score_rollout.prefix([[1.]], [[2.]])


if __name__ == '__main__':
    unittest.main()
