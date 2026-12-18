"""Unit tests for the V24 shortlist, evidence and controller replay."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from pose_lab.geometry import CELL
from recursive_lab import arm_score as audit, planner
from recursive_lab.robot import MODES, SPLITS, arm_layout, robot
from spatial_lab import robot as prior


STATE = np.tile([.45, .0, .116, .0, .0, .0, 1.], (3, 1))
GOAL = np.array([.59, .0])
CMD = np.array([.36, .0, .51, .0, .4])


def rerank(lock=False):
    commands = np.tile(CMD, (4, 1))
    commands[:, 2] += np.arange(4)*.002
    endpoints = np.tile(STATE, (4, 1, 1))
    endpoints[:, 0, :2] = GOAL
    forecasts = endpoints.copy()
    forecasts[0, 0, 0] += .015
    original = np.array([.012, .016, .022, .023])
    with patch.object(planner, '_predict', return_value=forecasts) as predict:
        selected, costs, info = planner._rerank(
            np.array([0]), original, np.zeros(4, int), np.empty((1, 0, 5)), None,
            commands, endpoints, None, dict(retained=lock), state=STATE, goal=GOAL,
            remaining=1, layout=(), z=None, weights={}, mode='residual', reference=STATE[0, 3:])
    assert predict.call_count == 1
    j = int(selected[0])
    return dict(commands=[commands[j].tolist()], cost_m=float(costs[j]),
                predicted=[endpoints[j].tolist()], retained=lock, **info)


class RecursiveArmTests(unittest.TestCase):
    def test_new_seeds_retain_held_shapes_and_reset_clearance(self):
        all_states = set()
        for key in SPLITS:
            rows = robot(key)
            self.assertEqual(len(rows), 3 if key == 'dev' else 6)
            for a, b in zip(arm_layout(key), prior.arm_layout(key)):
                np.testing.assert_array_equal(a, b)
            radii = [np.linalg.norm(c, axis=1).max()+CELL/np.sqrt(2) for c in arm_layout(key)]
            for (s, _, _), (other, _, _) in zip(rows, prior.robot(key)):
                self.assertFalse(np.array_equal(s, other))
                all_states.add(s.tobytes())
                gap = np.linalg.norm(s[:, None, :2]-s[None, :, :2], axis=-1)-np.add.outer(radii, radii)
                self.assertGreater((gap+np.eye(3)).min(), .01)
        self.assertEqual(len(all_states), 15)

    def test_cheapest_completion_per_command(self):
        commands = np.tile(CMD, (5, 1))
        commands[:, 2] += np.arange(5)*.002
        parent = np.array([0, 2, 3, 3, 2, 4, 1])
        indices, first = planner._shortlist(1, np.array([1., 0., 4., 2., 3., 8., 5.]),
                                             parent, commands[:, None], None)
        np.testing.assert_array_equal(indices, [1, 0, 3, 6])
        np.testing.assert_allclose(first, commands[[2, 0, 3, 1]])

    def test_recursive_choice_and_locked_guard(self):
        result = rerank()
        self.assertEqual(result['rerank']['selected'], 1)
        self.assertAlmostEqual(result['cost_m'], .016-.008)
        guarded = rerank(True)
        self.assertEqual(guarded['rerank']['selected'], 0)
        self.assertEqual(guarded['cost_m'], .012)
        for row in (result, guarded):
            audit._check_plan(json.loads(json.dumps(row, allow_nan=False)), row)

    def test_audit_catches_edited_rollout_even_for_losing_candidate(self):
        recorded = rerank()
        for field in ['endpoints', 'commands', 'adjusted_cost_m', 'selected', 'locked']:
            fake = deepcopy(recorded)
            trace = fake['rerank']
            if field == 'endpoints':
                trace[field][2][0][0] += .001
            elif field == 'commands':
                trace[field][3][3] += .02
            elif field == 'adjusted_cost_m':
                trace[field][2] += .01
            else:
                trace[field] = 0 if field == 'selected' else True
            with self.assertRaises((AssertionError, ValueError)):
                audit._check_plan(fake, recorded)

    def test_shared_probe_and_no_privileged_history(self):
        frames = np.arange(3)
        seen = [STATE, STATE+.001, STATE+.002]
        impulses = [.13, .23]
        for mode in MODES:
            with patch.object(planner.baseline, 'plan', return_value={'commands': []}) as probe:
                planner.plan(STATE, GOAL, 3, ('original', {}), (), mode, [])
                self.assertEqual(probe.call_args.args[5], 'orient')
            with patch.object(audit.base, 'estimate', side_effect=seen), patch.object(
                    planner, 'plan', side_effect=[dict(commands=[CMD]), dict(commands=[CMD+.01]),
                                                   dict(commands=[])]) as plan:
                result = audit._replay(frames, frames, None, None, GOAL, mode, None, (), impulses)
            self.assertEqual(result[-1], 'planner stop')
            for k, call in enumerate(plan.call_args_list):
                self.assertEqual(call.args[5], mode)
                self.assertEqual(len(call.args[-1]), k)
                for i, (before, command, after, impulse) in enumerate(call.args[-1]):
                    np.testing.assert_array_equal(before, seen[i])
                    np.testing.assert_array_equal(after, seen[i+1])
                    np.testing.assert_array_equal(command, CMD+.01*i)
                    self.assertEqual(impulse, impulses[i])

    def test_forecasts_are_separate_and_tied_to_the_same_executed_action(self):
        state = np.zeros((2, 3, 13))
        state[:, :, :7] = STATE
        state[1, 0, :2] = GOAL
        z = dict(state=state, ticks=[0, 1], contact=np.zeros((1, 3, 3)))
        sample = {}
        audit._stroke(sample, rerank(True), z, 0)
        self.assertAlmostEqual(sample['predicted_target_xyz_mm'], 0.)
        self.assertAlmostEqual(sample['rollout_target_xyz_mm'], 15.)
        self.assertFalse(sample['changed'])
        with patch.object(audit.base, '_mode_summary', return_value={}):
            stats = audit._mode_summary([dict(sensors=[sample, {}])])
        self.assertEqual(stats['reranked'], 1)
        self.assertEqual(stats['guard_locked'], 1)
        self.assertEqual(stats['on_selected']['strokes'], 1)
        self.assertEqual(stats['on_selected_contact']['strokes'], 0)


if __name__ == '__main__':
    unittest.main()
