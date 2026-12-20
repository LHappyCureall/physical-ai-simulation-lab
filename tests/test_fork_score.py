"""Test the V68 roster, controller interventions and conditional open-loop audit."""
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from fork_lab import robot, rotation, score, score_report, score_replay, score_rollout
from fork_lab.score_protocol import DESIGN, FAMILIES, fifth, roster, targets, verify_cases
from pose_lab.geometry import CELL
from refine_lab.score_metrics import indices


def last(ms=None, accepted=True):
    calls = [] if ms is None else [dict(stroke=4, queue_length=int(accepted), planning_ms=ms, allowed=int(accepted))]
    state = dict(searched=bool(calls), best_queue_mm=8. if calls and accepted else None)
    return dict(after={'4':state}, searches=calls, strokes=[None]*(4+int(bool(calls) and accepted)))


def forecast(delta):
    poses = np.zeros((len(delta), 3, 7))
    poses[..., 6] = 1.
    after = poses.copy()
    after[:, 0, 3:] = Rotation.from_euler('z', delta).as_quat()
    return dict(unrotated=poses.tolist(), yaw_delta=delta, path=after.tolist(), fork_cost_m=.0012, cost_m=.010,
                budget_cost_m=0., reach_cost_m=0., policy_cost_delta_m=0., commands=[[1., 2., 3., 4., .4]]*len(delta))


class TestForkScore(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(sum(robot.independence().values()), 1314)
        self.assertEqual(len(roster('qualify')), 12)
        self.assertEqual(len(roster('paired')), 108)
        self.assertEqual(len(roster('ablate')), 12)
        for i, s in enumerate(FAMILIES):
            observed = [x[::-1] for x in robot.arm_layout(s)]
            stats = score.scene(observed, 'paired', s)
            self.assertEqual(stats['footprint_ids'][0], 79+i)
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
        for args in [('qualify', 'east', 0), ('qualify', 'high', 6), ('ablate', 'east', 3), ('paired', 'low', 0, 'noprobe')]:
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


    def test_no_empty_deadline_pass(self):
        empty = dict(decisions=0, p95_ms=None, p95_under_100_ms=None)
        full = dict(work=dict(by_push={'5':dict(search=empty)}), search={'p95_under_100_ms':True},
                    trials=108, successes=70)
        self.assertIsNone(targets(full)['fifth_p95_under_100_ms'])
        self.assertFalse(targets(full)['at_least_65_percent'])
        full.update(successes=71)
        self.assertTrue(targets(full)['at_least_65_percent'])
        self.assertFalse(targets(full)['at_least_70_percent'])
        full.update(successes=76)
        self.assertTrue(targets(full)['at_least_70_percent'])

    def test_fifth_latency_includes_rejections(self):
        draws = np.array([[0, 1, 2], [2, 2, 2], [1, 0, 0]])
        rows = [last(80.), last(100., False), last()]
        values = score.latency(rows, draws)
        np.testing.assert_allclose(values, [99., np.nan, 98.])
        self.assertEqual(score.timing_interval(values)['valid_draws'], 2)
        rows[1]['searches'] *= 2
        with self.assertRaises(ValueError):
            fifth(rows[1])
        rows[2]['strokes'].append(None)
        with self.assertRaises(ValueError):
            fifth(rows[2])

    def test_independent_deadline_at_exactly_100(self):
        row = last(100., False)
        t = dict(decisions=1, p95_ms=100., at_least_100_ms=1, p95_under_100_ms=False)
        summary = dict(work=dict(by_push={'5':dict(search=t, executed=0)}))
        with patch.object(score_report, 'earlier', return_value=[dict(fifth=False)]):
            self.assertEqual(score_report.check([row], summary)[0]['fifth_ms'], 100.)
            t['p95_under_100_ms'] = True
            with self.assertRaisesRegex(ValueError, 'fifth P95'):
                score_report.check([row], summary)

    def test_yaw_projection_keeps_the_old_poses(self):
        row = forecast([.10, -.06])
        projected = score.unrotated(row, 'full', 2)
        self.assertEqual(projected['path'], row['unrotated'])
        self.assertAlmostEqual(projected['cost_m'], .0088)
        row['path'][1][0][3:] = (-np.array(row['path'][1][0][3:])).tolist()
        score.unrotated(row, 'full', 2)
        row['path'][1][0][0] += .01
        with self.assertRaises(AssertionError):
            score.unrotated(row, 'full', 2)

    def test_interventions_apply_to_entire_queue(self):
        row = forecast([0., .10])
        for mode in ('norotation', 'nofork'):
            with self.assertRaises(ValueError):
                score.unrotated(row, mode, 2)
        with self.assertRaises(ValueError):
            score.unrotated(row, 'full', 1)
        row['reach_cost_m'] = .003
        with self.assertRaises(ValueError):
            score.unrotated(row, 'nolearn', 2)
        row['yaw_delta'][1] = .07
        with self.assertRaisesRegex(ValueError, 'Reported yaw'):
            score.unrotated(row, 'full', 2)

    def test_branch_winner_requires_distinct_command(self):
        a = dict(forecast([0.]), cost_m=.004, feasible=True, fork_cost_m=0., body=0)
        b = dict(a, cost_m=.005, fork_cost_m=.003)
        h = dict(finalists=[a, b, dict(b, cost_m=.001, feasible=False)], selected=0)
        self.assertFalse(score.switches(h, 2, np.zeros(2), 'full')['fork'])
        b['commands'] = [[.3, 0., .4, 0., .4]]
        self.assertTrue(score.switches(h, 2, np.zeros(2), 'full')['fork'])
        b.update(body=1, budget_cost_m=.0045)
        changes = score.switches(h, 2, np.zeros(2), 'full')
        self.assertTrue(changes['learn'])
        self.assertFalse(changes['network'])
        h['selected'] = 1
        with self.assertRaises(ValueError):
            score.switches(h, 2, np.zeros(2), 'full')

    def test_yaw_wrap_and_shared_prefix(self):
        p = np.zeros((2, 7))
        p[:, 3:] = Rotation.from_euler('z', [179., -179.], degrees=True).as_quat()
        np.testing.assert_allclose(score_rollout.errors(p, p[::-1]), 2.)
        self.assertEqual(score_rollout.prefix([[1], [3]], [[1], [2]]), 1)
        with self.assertRaises(ValueError):
            score_rollout.prefix([[2]], [[1]])

    def test_angular_update_is_causal(self):
        p = np.array(forecast([0., 0.])['unrotated'])
        commands = np.array([[.32, .01, .39, .02, .4], [.45, .03, .49, .05, .4]])
        weights = np.linspace(-.003, .004, 27)
        a, _ = rotation.apply(weights, p[0], commands[:1], p[:1], .33, .21, .17)
        b, _ = rotation.apply(weights, p[0], commands, p, .33, .21, .17)
        np.testing.assert_allclose(a[0], b[0], atol=1.e-12)

    def test_overlapping_windows_are_resampled_together(self):
        def w(error, n):
            x = dict(yaw_before_deg=error, yaw_after_deg=1., rotation_before_deg=error,
                     rotation_after_deg=1., contact_strokes=2)
            return dict(steps=[x]*n)
        rows = [dict(windows=[w(2., 4), w(3., 3)]), dict(windows=[w(10., 2)])]
        samples = np.array([[0, 1], [1, 1], [0, 0]])
        result = score_rollout.summary(rows, samples, 2, repeated=True)
        self.assertEqual(result['windows'], 3)
        self.assertEqual(result['layouts'], 2)
        self.assertAlmostEqual(result['yaw_deg']['improvement'], 4.)
        complete = score_rollout.summary(rows, samples, 2, complete=True)
        self.assertEqual(complete['windows'], 1)
        self.assertEqual(complete['yaw_deg']['valid_draws'], 2)
        self.assertAlmostEqual(complete['yaw_deg']['improvement'], 1.)


if __name__ == '__main__':
    unittest.main()
