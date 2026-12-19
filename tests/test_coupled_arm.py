"""V28 synthetic MPC, timing and independent audit tests. No Kit or Torch needed."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from coupled_lab import arm_score as audit, planner
from coupled_lab.robot import MODES, SPLITS, arm_layout, robot
from implicit_lab import robot as previous
from pose_lab.geometry import CELL


STATE, GOAL, _ = robot('dev')[0]
CELLS = arm_layout('dev')
PROBE = np.array([.36, .0, .45, .0, .4])


def _mock_push(states, commands, layout, points, weights):
    # Deterministic endpoint predictor with uncertainty and a target/neighbor tradeoff.
    pred = states.copy()
    distance = commands[:, 2, None]-states[:, :, 0, 0]+.049
    distance += points[None, :, 0, 0]*.002
    pred[:, :, 0, 0] += distance
    pred[:, :, 0, 1] += (commands[:, 3]-commands[:, 1])[:, None]
    pred[:, :, 1, 0] += np.maximum(distance-.036, 0.)*1.5
    return pred


def _plan(mode):
    pose = STATE.copy()
    pose[0, 0] += .045
    history = [(STATE, PROBE, pose, .1)]
    posterior = np.ones(len(planner.GRID))/len(planner.GRID)
    with patch.object(planner, 'update', return_value=(np.zeros((1, 3, 8)), posterior)), patch.object(
            planner, '_predict', side_effect=_mock_push) as predictor:
        result = planner.plan(pose, GOAL, 2, (((None, None), None), None), CELLS, mode, history)
    return result, predictor


class CoupledArmTests(unittest.TestCase):
    def test_distinct_reset_seeds_and_shared_shapes(self):
        seen = set()
        for split, seed in zip(('dev', 'low', 'high'), (28061, 28062, 28063)):
            self.assertEqual(SPLITS[split][0], seed)
            radii = [np.linalg.norm(c, axis=1).max()+CELL/np.sqrt(2.) for c in arm_layout(split)]
            for (s, _, _), (other, _, _) in zip(robot(split), previous.robot(split)):
                self.assertFalse(np.array_equal(s, other))
                gap = np.linalg.norm(s[:, None, :2]-s[None, :, :2], axis=-1)-np.add.outer(radii, radii)
                self.assertGreater((gap+np.eye(3)).min(), .01)
                seen.add(s.tobytes())
        self.assertEqual(len(seen), 15)

    def test_sigma_points_reproduce_unclipped_moments(self):
        weights = np.exp(-np.sum(planner.GRID.astype(float)**2, axis=1)/.13)
        weights /= weights.sum()
        latent = np.ones((1, 3, 8))
        points = planner._points(latent, weights)
        self.assertEqual(points.shape, (5, 3, 8))
        np.testing.assert_array_equal(points[:, 1:], 1.)
        grid = planner.GRID.astype(float)
        reduced = points[:, 0, :2]
        np.testing.assert_allclose(planner.PROB @ reduced, weights @ grid, atol=1.e-9)
        np.testing.assert_allclose(reduced.T @ (planner.PROB[:, None]*reduced),
                                   grid.T @ (weights[:, None]*grid), atol=1.e-9)

    def test_neighbor_assignments_are_outward_and_within_budget(self):
        state = np.tile([.4, 0., .116, 0., 0., 0., 1.], (3, 1))
        state[1, 0] = .512
        state[2, 0] = .75
        end = np.tile(state, (1, 5, 1, 1))
        end[:, :, 1, 0] += .018
        cells = tuple(np.zeros((1, 2)) for _ in range(3))
        _, shifts, goals = planner._placement(state, [.5, 0.], end, cells)
        np.testing.assert_allclose(shifts, [[.018, 0.]])
        np.testing.assert_allclose(goals[0], [[.530, 0.], [.750, 0.]])
        self.assertLessEqual(shifts.max(), planner.legacy.LIMIT)

    def test_matched_search_and_distinct_criteria(self):
        plain, push = _plan('target')
        joint, _ = _plan('joint')
        a, b = plain['coupled'], joint['coupled']
        self.assertEqual(push.call_count, 2)
        for call in push.call_args_list:
            states, commands, layout, points, weights = call.args
            self.assertLessEqual(len(states)*len(points), 100)
            self.assertEqual(commands.shape, (len(states), 5))
            self.assertEqual(states.shape[1:], (5, 3, 7))
        np.testing.assert_array_equal(a['queues'], b['queues'])
        np.testing.assert_array_equal(a['drift_m'], b['drift_m'])
        self.assertEqual(a['selected'], int(np.argmin(a['target_m'])))
        self.assertEqual(b['selected'], int(np.argmin(b['joint_m'])))
        self.assertLess(b['cvar_m'][b['selected']], a['cvar_m'][a['selected']])
        self.assertEqual(len(joint['commands']), 2)

    def test_replay_checks_forecast_but_does_not_compare_wall_times(self):
        plan, _ = _plan('joint')
        recorded = json.loads(json.dumps(plan, allow_nan=False))
        recorded['planning_ms'] = 115.
        audit._check_plan(recorded, plan)
        audit._check_plan(dict(recorded, planning_ms=4000.), plan)
        with self.assertRaises(ValueError):
            audit._check_plan(dict(recorded, planning_ms=-1.), plan)
        bad = deepcopy(recorded)
        bad['coupled']['drift_m'][0][0] += .003
        with self.assertRaises(AssertionError):
            audit._check_plan(bad, plan)
        bad = deepcopy(recorded)
        bad['coupled']['cvar_m'][0] += .001
        with self.assertRaises(AssertionError):
            audit._check_plan(bad, deepcopy(bad))

    def test_camera_history_and_common_probe(self):
        frames = np.arange(2)
        for mode in MODES:
            with patch.object(planner.guard, 'plan', return_value=dict(commands=[PROBE])) as legacy:
                planner.plan(STATE, GOAL, 3, ('old', None), CELLS, mode, [])
                self.assertEqual(legacy.call_args.args[5], 'guard' if mode == 'guard' else 'risk')
            with patch.object(audit.base, 'estimate', return_value=STATE), patch.object(
                    planner, 'plan', side_effect=[dict(commands=[PROBE]), dict(commands=[])]) as controller:
                seen, logs, commands, status = audit._replay(
                    frames, frames, None, None, GOAL, mode, None, CELLS, [.08])
            self.assertEqual(status, 'planner stop')
            self.assertEqual((len(seen), len(logs), len(commands)), (2, 2, 1))
            self.assertEqual(controller.call_args_list[0].args[-1], [])
            self.assertEqual(controller.call_args_list[1].args[-1][0][-1], .08)

    def test_separate_cohorts_pool_timing_and_check_every_checkpoint(self):
        cohorts = {}
        for split, ms in [('low', 20.), ('high', 40.)]:
            rows = []
            for i in range(6):
                trials = {m: dict(final_mm=80., distance_mm=[80.], status='planner stop',
                                  planner_calls=1, planning_ms=[ms], sensors=[], strokes=0,
                                  changed_vs_initial=0, total_turn_deg=0., final_angle_deg=0.,
                                  peak_mm=0., max_endpoint_mm=0., screen=[],
                                  **audit.base._updates([], np.zeros((3, 2)))) for m in MODES}
                commands = {m: np.empty((0, 5)) for m in MODES}
                pairs = {f'{a}_vs_{b}': audit.base._pair(a, b, trials, commands)
                         for a, b in audit.combinations(MODES, 2)}
                rows.append(dict(case=i, paired=pairs, **trials))
            vision = dict(valid=18, total=18, mean_xyz_mm=.1, max_xyz_mm=.2,
                          mean_angle_deg=.15, max_angle_deg=.25)
            group = audit._summarize(split, 'model', 'scan', {}, rows, vision)
            group.update(v22_sha256='baseline', v23_sha256='archive')
            cohorts[split] = group
        merged = audit.combine(cohorts)
        self.assertEqual(merged['joint']['timing']['median_ms'], 30.)
        self.assertIsNone(merged['joint']['postprobe_timing']['median_ms'])
        self.assertEqual(merged['guard']['stopped'], 12)
        self.assertEqual(len(merged['paired']), 6)
        json.dumps(merged, allow_nan=False)
        for key in ('model_sha256', 'v22_sha256', 'v23_sha256'):
            invalid = dict(cohorts, high=dict(cohorts['high'], **{key: 'wrong'}))
            with self.assertRaises(ValueError):
                audit.combine(invalid)


if __name__ == '__main__':
    unittest.main()
