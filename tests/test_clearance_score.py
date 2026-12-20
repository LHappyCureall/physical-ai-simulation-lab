"""Independent V64 schedule, early contact, candidate and late outcome checks."""
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from clearance_lab import robot, score, score_replay, score_report, score_shadow
from clearance_lab.score_protocol import DESIGN, FAMILIES, finish, roster, verify_cases
from pose_lab.geometry import CELL
from refine_lab.score_metrics import indices


def decision():
    f = dict(value=.2, logit=.1, budget_cost_m=.001, policy_cost_delta_m=.001, onset_cost_m=.002,
             underpush_cost_m=.002, pose_cost_m=-.003, base_cost_m=.010, cost_m=.013,
             reach=.5, reach_cost_m=0.)
    return dict(compact=True, finalists=[dict(f, feasible=False), dict(f, feasible=True)],
                learning=dict(joint=True, behavior_p=[0., 1.], prior_pick=1), selected=1,
                h=2, cap=2, predecessors=9, expanded_parents=2, adaptive=True, extra_rays=4)


def plan():
    command = [.36, 0., .46, 0., .4]
    return dict(commands=[command],
                clearance=dict(accepted=True, before_mm=11., after_mm=11., original=command,
                               margin_mm=8., modified=False, alternatives=0))


class TestClearanceScore(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(sum(robot.independence().values()), 1150)
        self.assertEqual(len(roster('qualify')), 10)
        self.assertEqual(len(roster('paired')), 108)
        self.assertEqual(len(roster('ablate')), 12)
        for i, s in enumerate(FAMILIES):
            observed = [x[::-1] for x in robot.arm_layout(s)]
            stats = score.scene(observed, 'paired', s)
            self.assertEqual(stats['footprint_ids'][0], 75+i)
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
        for args in [('qualify', 'east', 0), ('ablate', 'east', 3), ('paired', 'low', 0, 'noprobe')]:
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

    def test_opening_phase_and_threshold(self):
        z = dict(ticks=[0, 6], phase=np.arange(6), paddle=np.zeros((6, 3)), state=np.zeros((7, 3, 13)))
        z['state'][6, 0, 0] = .015
        z['paddle'][1, 0] = 1.e-7
        z['paddle'][2, 0] = .2
        p = plan()
        r = score.opening(p, 'full', z)
        self.assertFalse(r['any_early'])
        self.assertEqual(r['shift_mm'], 15.)
        z['paddle'][1, 1] = .02
        r = score.opening(p, 'full', z)
        self.assertTrue(r['any_early'])
        self.assertFalse(r['descent'])
        z['paddle'][1, 0] = .01
        self.assertTrue(score.opening(p, 'full', z)['descent'])
        for mode in ('noprobe', 'v46'):
            with self.assertRaises(ValueError):
                score.opening(p, mode, z)
        p['clearance']['after_mm'] = 7.9
        with self.assertRaises(ValueError):
            score.opening(p, 'full', z)
        p['commands'] = []
        p['clearance'].update(accepted=False, after_mm=None, modified=True)
        self.assertFalse(score.opening(p, 'full', {})['executed'])

    def test_accepted_command_requires_free_approach(self):
        p = plan()
        obs = np.zeros((3, 7))
        obs[:, 6] = 1.
        obs[:, 0] = [.43, .60, .61]
        geometry = [np.zeros((1, 2))]*3
        from clearance_lab.probe import separation
        from reach_lab.contact import frame
        distance = separation(frame(obs, geometry), np.array([[.36, 0.]]))[0]*1000
        p['clearance'].update(before_mm=distance, after_mm=distance)
        score.geometry(p, obs, geometry)
        p['clearance']['after_mm'] += .2
        with self.assertRaises(AssertionError):
            score.geometry(p, obs, geometry)

    def test_ablation_checks_all_finalists(self):
        h = decision()
        score.options(h, 'full', 2)
        with self.assertRaisesRegex(ValueError, 'expansion'):
            score.options(h, 'noexpand', 2)
        h.update(adaptive=False, extra_rays=0)
        score.options(h, 'noexpand', 2)
        h.update(adaptive=True, extra_rays=4)
        h['finalists'][0].update(reach=.8, reach_cost_m=-.0027, cost_m=.0103)
        score.options(h, 'full', 2)
        with self.assertRaisesRegex(ValueError, 'reachability'):
            score.options(h, 'noreach', 2)
        with self.assertRaises(ValueError):
            score.options(h, 'v46', 2)
        h['learning']['behavior_p'] = [.3, .7]
        with self.assertRaisesRegex(ValueError, 'deterministic'):
            score.options(h, 'full', 2)

    def test_outcome_is_assigned_once(self):
        state = dict(breach=False, passed=False, executed=True, searched=True, best_queue_mm=10.,
                     selected_queue_mm=12.)
        row = dict(after={'4':state}, success=False, peak_mm=15.)
        self.assertEqual(finish(row), 'missed_alternative')
        state['selected_queue_mm'] = 10.
        self.assertEqual(finish(row), 'forecast_miss')
        state.update(best_queue_mm=11., selected_queue_mm=11.)
        self.assertEqual(finish(row), 'no_forecast_hit')
        row['success'] = True
        self.assertEqual(finish(row), 'recovered')
        row.update(success=False, peak_mm=20.1)
        self.assertEqual(finish(row), 'new_breach')
        state['breach'] = True
        self.assertEqual(finish(row), 'breached_earlier')

    def test_reach_calibration_by_stroke(self):
        def row(success, p):
            s = dict(stroke=4, queue_length=1, adaptive=True, extra_rays=4, allowed=3,
                     adjustments=dict(reach=p))
            return dict(searches=[s], success=success)
        labels = score.reach([row(True, .9), row(False, .4)])
        self.assertEqual(labels['4']['calibration']['n'], 0)
        self.assertEqual(labels['5']['calibration']['successes'], 1)
        self.assertAlmostEqual(labels['5']['calibration']['brier'], .085)
        self.assertEqual(labels['5']['extra_rays'], 8)

    def test_lightweight_review_recounts_terminal_options_and_changes(self):
        fourth = dict(miss_mm=12., cumulative_peak_mm=19.)
        state = dict(breach=False, passed=False, executed=True, searched=True, best_queue_mm=9.,
                     selected_queue_mm=11.)
        p = dict(executed=True, modified=True, descent=False, any_early=False, target_ns=.6, shift_mm=11.)
        r = dict(strokes=[{}, {}, {}, fourth], after={'4':state}, success=False, peak_mm=19., probe=p)
        summary = dict(terminal=dict(pending=1, possible=1, selected=0),
                       probe=dict(executed=1, changed=1, any_early=0, short_motion=0, target_descent=0, high_ns=0),
                       finish=dict(missed_alternative=1))
        with patch.object(score_report, 'recount', return_value=[{}]):
            labels = score_report.check([r], summary)
            self.assertEqual(labels, [dict(pending=True, possible=True, selected=False)])
            state['best_queue_mm'] = 10.01
            with self.assertRaisesRegex(ValueError, 'terminal possible'):
                score_report.check([r], summary)
            state['best_queue_mm'] = 9.
            p['modified'] = False
            with self.assertRaisesRegex(ValueError, 'modified probes'):
                score_report.check([r], summary)

    def test_shadow_keeps_feasibility_and_counts_only_first_action(self):
        def command(i, cost):
            return dict(value=0., logit=0., reach=.5, policy_cost_delta_m=0., reach_cost_m=0.,
                        budget_cost_m=0., cost_m=cost, commands=[[i]], feasible=True, body=0)
        pool = [command(1, .001), command(2, .002), command(3, -.9)]
        pool[-1]['feasible'] = False
        h = dict(finalists=pool, selected=0)
        deployed = np.array([[0., 0., .5]]*3)
        candidate = np.array([[0., 0., .05], [0., 0., .95], [0., 0., 1.]])
        x = score_shadow.choices(h, deployed, candidate, 1)
        self.assertEqual(x['indices']['candidate'], 1)
        self.assertEqual(x['changed'], ['candidate'])
        pool[1]['commands'] = [[1], [2]]
        x = score_shadow.choices(h, deployed, candidate, 2)
        self.assertEqual(x['indices']['candidate'], 1)
        self.assertEqual(x['changed'], [])
        h['selected'] = 2
        with self.assertRaises(ValueError):
            score_shadow.choices(h, deployed, candidate, 1)


if __name__ == '__main__':
    unittest.main()
