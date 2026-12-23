"""Test the V76 roster, controller interventions and conditional open-loop audit."""
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cycle_lab import score_rollout as base
from stage_lab import backward, robot, score, score_replay, score_rollout
from stage_lab.score_protocol import (DESIGN, FAMILIES, FIXED, last_push, roster, shared_pending,
                                      staging, verify_cases)
from reach_lab import contact
from pose_lab.geometry import CELL
from refine_lab.score_metrics import indices


def forecast(delta):
    poses = np.zeros((len(delta), 3, 7))
    poses[..., 6] = 1.
    after = poses.copy()
    after[:, 0, 3:] = Rotation.from_euler('z', delta).as_quat()
    return dict(stage_cost_m=.002, lanes=5, unrotated=poses.tolist(), yaw_delta=delta, path=after.tolist(), fork_cost_m=0., world_cost_m=.0012, cost_m=.010,
                budget_cost_m=0., reach_cost_m=0., policy_cost_delta_m=0., commands=[[1., 2., 3., 4., .4]]*len(delta))


class TestStageScore(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(sum(robot.independence().values()), 1642)
        self.assertEqual(len(roster('qualify')), 12)
        self.assertEqual(len(roster('paired')), 108)
        self.assertEqual(len(roster('ablate')), 12)
        for i, s in enumerate(FAMILIES):
            observed = [x[::-1] for x in robot.arm_layout(s)]
            stats = score.scene(observed, 'paired', s)
            self.assertEqual(stats['footprint_ids'][0], 87+i)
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
        for args in [('qualify', 'east', 0), ('qualify', 'high', 6), ('ablate', 'east', 3), ('paired', 'low', 0, 'noback')]:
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


    def test_baseline_cannot_use_new_fields(self):
        score.validate(dict(finalists=[]), 1, 'v46')
        for addition in (dict(budget_level='normal'), dict(staging_rays=0),
                         dict(finalists=[dict(lanes=0)])):
            h = dict(finalists=[])
            h.update(addition)
            with self.assertRaises(ValueError):
                score.validate(h, 1, 'v46')

    def test_charge_projection_preserves_winner_and_log(self):
        f = forecast([.03])
        h = dict(budget_level='normal', backward=True, staging_rays=2, move_rays=2,
                 generated=0, screened=18, kept=12, finalists=[f], tested_children=0,
                 fork=False, rotation=True, gpu=True, learning=dict(mode='full'))
        plans = [{}, {}, dict(horizon=h)]
        projected, mode = score.project(plans, 'full')
        item = projected[2]['horizon']['finalists'][0]
        self.assertEqual(mode, 'full')
        self.assertAlmostEqual(item['cost_m'], .010-.002-.0012)
        self.assertEqual(item['path'], f['unrotated'])
        self.assertEqual(f['cost_m'], .010)
        self.assertNotEqual(f['path'], item['path'])

    def test_backward_controls_and_budget(self):
        h = dict(budget_level='normal', backward=True, staging_rays=3, move_rays=2,
                 generated=4, screened=19, finalists=[forecast([.10])])
        for k in (2, 3):
            score.validate(h, k, 'full')
            score.validate(dict(h, budget_level='fixed'), k, FIXED)
        for change in (dict(move_rays=11), dict(staging_rays=-1), dict(screened=8),
                       dict(budget_level='fixed'), dict(backward=False)):
            with self.assertRaises(ValueError):
                score.validate(dict(h, **change), 2, 'full')
        for key, value in (('lanes', -1), ('lanes', 36), ('lanes', 0.), ('stage_cost_m', .0251),
                           ('stage_cost_m', np.nan)):
            altered = dict(h['finalists'][0], **{key:value})
            with self.assertRaises(ValueError):
                score.validate(dict(h, finalists=[altered]), 3, 'full')
        for k, mode in ((1,'full'), (4,'full'), (2,'noback'), (3,'noback')):
            with self.assertRaises(ValueError):
                score.validate(h, k, mode)
            no_access = dict(h, backward=False, move_rays=0, staging_rays=0,
                             finalists=[dict(lanes=0, stage_cost_m=0.)])
            score.validate(no_access, k, mode)

    def test_budget_uses_observation_and_material_estimate(self):
        state = np.array([[.019,0], [.10,.15], [.08,.12]])
        goal = np.zeros(2)
        self.assertEqual(score.expected_budget(state, goal, .25, 2, 'full'), 'light')
        self.assertEqual(score.expected_budget(state, goal, .41, 2, 'full'), 'deep')
        self.assertEqual(score.expected_budget(state, goal, .41, 3, 'full'), 'normal')
        self.assertEqual(score.expected_budget(state, goal, .41, 4, 'full'), 'light')
        state[2, :] = [.07,0]
        self.assertEqual(score.expected_budget(state, goal, .25, 2, 'full'), 'deep')
        self.assertEqual(score.expected_budget(state, goal, .25, 2, FIXED), 'fixed')

    def test_match_needs_body_and_exact_command(self):
        cmd = np.array([[.4, .03, .46, .02, .37]])
        h = dict(move_rays=1, selected=0, finalists=[dict(body=1, commands=cmd.tolist(), feasible=True)])
        self.assertTrue(score.matches(h, cmd, [1], 'move')['move_selected'])
        self.assertFalse(score.matches(h, cmd, [2], 'move')['move_selected'])
        self.assertFalse(score.matches(h, cmd+1.e-9, [1], 'move')['move_selected'])
        with self.assertRaises(ValueError):
            score.matches(h, [], [], 'move')

    def test_proposal_replay_and_next_observation(self):
        layout = robot.arm_layout('low')
        pose, goal, _ = robot.protocol('paired')[2]('low')[0]
        pose = pose[:, :7]
        obs = np.repeat(pose[None], 4, axis=0)
        stage, moves, _ = backward.propose(pose, pose, goal, contact.frame(pose, layout), layout, 3)
        f = dict(path=[pose.tolist()], predicted_hit_mass=0., body=0, commands=[[0.]*5], feasible=True)
        f['lanes'], f['stage_cost_m'] = backward.charge(f, pose, goal, layout, 3)
        h = dict(staging_rays=len(stage), move_rays=len(moves), finalists=[f], selected=0)
        row = dict(stroke=2, queue_length=1)
        score.access(row, h, obs, goal, layout)
        self.assertEqual(row['observed_lanes'], f['lanes'])
        obs[3] = np.nan
        score.access(row, h, obs, goal, layout)
        self.assertIsNone(row['observed_lanes'])
        f['lanes'] += 1
        with self.assertRaises(ValueError):
            score.access(row, h, obs, goal, layout)

    def test_forecast_errors_use_available_measurements(self):
        def decision(a,b):
            common = dict(backward=True, queue_length=1, selected_lanes=a, observed_lanes=b,
                          stage_changed=False, staging_rays=4, move_rays=1, selected_body=0,
                          budget_level='normal')
            common.update({f'{name}_{key}':False for name in ('move','staging')
                           for key in ('selected','reviewed','feasible')})
            return common
        record = staging([decision(1, None), decision(0, 5), decision(3, 0)])
        self.assertEqual((record['selected'], record['measured'], record['lanes_mae']), (3, 2, 4.))
        self.assertEqual((record['false_open'], record['false_blocked']), (1, 1))

    def test_probe_and_later_descent_have_separate_counts(self):
        from stage_lab.score_protocol import post_probe_contacts
        phase = np.array([1,2,1,2,0,1,2])
        impulses = np.zeros((7,3))
        impulses[0,0], impulses[2,1], impulses[6,2] = 120., 2.3, 1.7
        events = score.contact_history(np.array([0,2,4,7]), phase, impulses)
        self.assertEqual(len(events), 2)
        self.assertTrue(events[0]['neighbor'])
        self.assertFalse(events[1]['descent'])
        q = post_probe_contacts([dict(strokes=[{}]*3, post_probe=events)])
        self.assertEqual((q['executed'], q['descent_layouts'], q['max_descent_ns']), (2, 1, 2.3))

    def test_pending_denominator(self):
        def row(issued, searched, ok, lost=False):
            after = dict(executed=True, breach=lost, passed=False, searched=searched,
                         best_queue_mm=4. if issued else None)
            return dict(strokes=[{}]*(4+int(issued)), planning_ms=[2.]*5, success=ok, after={'4':after},
                        searches=[dict(stroke=4, queue_length=int(issued))] if searched else [])
        a, b = row(True, True, True), row(False, True, False)
        c, d = row(True, True, False, True), row(False, False, False)
        m = last_push([a, b, c, d])
        self.assertEqual((m['calls'], m['searches'], m['actions']), (4,3,2))
        self.assertEqual((m['pending'], m['pending_with_search'], m['pending_with_action']), (3,2,1))
        both = shared_pending([dict(v46=a,full=b), dict(v46=a,full=c)], 'v46', 'full')
        self.assertEqual(both, dict(layouts=1, left_recovered=1, right_recovered=0))

    def test_new_model_receives_inferred_geometry(self):
        from stage_lab import world
        with patch.object(base, 'analyze') as run:
            score_rollout.analyze(Path('.'),'paired','full',{}, {}, {})
        self.assertIs(run.call_args.kwargs['correction'], world.apply)


if __name__ == '__main__':
    unittest.main()
