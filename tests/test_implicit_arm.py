"""V26 CVaR, MPC and trajectory audit tests, without Isaac Sim or Torch."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from implicit_lab import arm_score as audit, planner
from implicit_lab.robot import MODES, SPLITS, arm_layout, robot
from pose_lab.geometry import CELL
from recursive_lab import robot as previous


STATE = np.tile([.45, 0., .116, 0., 0., 0., 1.], (3, 1))
CMD = np.array([.36, .0, .51, .0, .4])
GOAL = np.array([.59, .0])


def _decision(mode):
    cmds = np.tile(CMD, (2, 1))
    cmds[1, 2] += .01
    poses = np.tile(STATE, (2, 1, 1))
    p = np.ones(len(planner.search.GRID))
    p /= p.sum()
    loss = np.array([[.020], [.023]])*np.ones((1, len(p)))
    drift = np.array([.050, .017])[:, None, None]*np.ones((2, len(p), 1))
    with patch.object(planner, '_rollout', return_value=(loss, drift)):
        ids, costs, log = planner._rerank(
            np.array([0]), np.array([.021, .024]), np.zeros(2, int), np.empty((1, 0, 5)), None,
            cmds, poses, None, dict(retained=True), state=STATE, goal=GOAL, origin=STATE,
            layout=(), z=None, weights={}, posterior=p, mode=mode)
    return dict(commands=cmds[ids].tolist(), predicted=poses[ids].tolist(), cost_m=float(costs[ids[0]]),
                hypotheses=p.tolist(), **log)


class ImplicitArmTests(unittest.TestCase):
    def test_new_layouts_keep_held_shapes_and_clearance(self):
        seen = set()
        for split, count in [('dev', 3), ('low', 6), ('high', 6)]:
            self.assertEqual(len(robot(split)), count)
            self.assertEqual(SPLITS[split][0], previous.SPLITS[split][0]+2000)
            radii = [np.linalg.norm(c, axis=1).max()+CELL/np.sqrt(2.) for c in arm_layout(split)]
            for (s, g, p), (old, _, _) in zip(robot(split), previous.robot(split)):
                self.assertFalse(np.array_equal(s, old))
                self.assertGreater(g[0]-s[0, 0], .1)
                self.assertEqual(p[0, 1], SPLITS[split][2])
                gap = np.linalg.norm(s[:, None, :2]-s[None, :, :2], axis=-1)-np.add.outer(radii, radii)
                self.assertGreater((gap+np.eye(3)).min(), .01)
                seen.add(s.tobytes())
        self.assertEqual(len(seen), 15)

    def test_exact_weighted_cvar_fractional_boundary(self):
        values = np.array([[.005, .1, .020], [.01, .015, .045]])
        post = np.array([.35, .05, .60])
        result = planner._cvar(values, post)
        np.testing.assert_allclose(result, [.040, .045])
        np.testing.assert_allclose(planner._cvar(values, np.array([1., 0., 0.])), values[:, 0])

    def test_guard_can_be_overridden_by_risk_and_regret(self):
        self.assertEqual(planner.LIMIT, .020)
        costs = np.array([.013, .01, .017])
        risk = np.array([.033, .035, .011])
        self.assertEqual(planner._select(costs, risk, True, False), (0, False))
        self.assertEqual(planner._select(costs, risk, True, True), (2, False))
        self.assertEqual(planner._select(costs, risk+.03, True, True), (2, True))
        costs[0] = .019
        self.assertEqual(planner._select(costs, risk*.5, True, True), (1, False))

    def test_scenarios_hold_commands_and_materials_fixed_across_horizon(self):
        seq = np.broadcast_to(CMD, (2, 2, 5)).copy()
        seq[1, :, 2] += .01
        grid = planner.search.GRID
        history = []

        def push(state, command, layout, w, z, branches):
            history.append((state.copy(), command.copy(), z.copy()))
            self.assertFalse(branches)
            end = state.copy()
            end[:, 1, 0] += .015
            return end[:, None], {}

        with patch.object(planner, 'push', side_effect=push):
            loss, drift = planner._rollout(STATE, GOAL, STATE, seq, [None]*3, np.zeros((1, 3, 8)), {})
        self.assertEqual(loss.shape, (2, len(grid)))
        self.assertEqual(len(history), 2)
        for i, (s, command, z) in enumerate(history):
            np.testing.assert_array_equal(command, np.repeat(seq[:, i], len(grid), axis=0))
            np.testing.assert_array_equal(z[:, 0, :2], np.tile(grid, (2, 1)))
            np.testing.assert_allclose(s[:, 1, 0], STATE[1, 0]+.015*i)
            np.testing.assert_allclose(drift[:, :, i], .015*(i+1))

    def test_audit_recomputes_tail_and_fails_on_corrupted_queue(self):
        plain = _decision('expected')
        risk = _decision('risk')
        self.assertEqual(plain['mpc']['selected'], 0)
        self.assertEqual(risk['mpc']['selected'], 1)
        for row in [plain, risk]:
            audit._check_plan(json.loads(json.dumps(row, allow_nan=False)), row)
        bad = deepcopy(risk)
        bad['mpc']['queues'][0][0][2] += .01
        with self.assertRaises(AssertionError):
            audit._check_plan(bad, risk)
        bad = deepcopy(risk)
        bad['mpc']['cvar_m'][1] = .029
        with self.assertRaises(AssertionError):
            audit._check_plan(bad, deepcopy(bad))

    def test_peak_and_endpoint_differ_and_are_relative_to_reset(self):
        state = np.zeros((5, 3, 13))
        state[..., :7] = STATE
        state[2:, 2, 0] += [.012, .047, .016]
        z = dict(ticks=[0, 2, 4], state=state, contact=np.zeros((4, 3, 3)))
        sensor = {}
        audit._stroke(sensor, _decision('risk'), z, 1)
        self.assertAlmostEqual(sensor['neighbor_endpoint_mm'], 16.)
        self.assertAlmostEqual(sensor['neighbor_peak_mm'], 47.)
        self.assertTrue(sensor['mpc']['changed_push'])
        self.assertTrue(sensor['mpc']['changed_vs_expected'])
        self.assertTrue(sensor['mpc']['push_changed_vs_expected'])
        with patch.object(audit.previous, '_mode_summary', return_value={}):
            result = audit._mode_summary([dict(sensors=[sensor], peak_mm=47., max_endpoint_mm=16.,
                                              final_mm=9.)])
        self.assertEqual(result['peak_violations'], 1)
        self.assertEqual(result['endpoint_violations'], 0)
        self.assertEqual(result['within_10_mm_and_limit'], 1)
        json.dumps(result, allow_nan=False)

    def test_common_probe_and_replay_only_prior_actions(self):
        frames = np.arange(3)
        observations = [STATE, STATE+.01, STATE+.02]
        for mode in MODES:
            with patch.object(planner.v24.baseline, 'plan', return_value={'commands': []}) as probe:
                planner.plan(STATE, GOAL, 3, ('prior', {}), (), mode, [])
                self.assertEqual(probe.call_args.args[5], 'orient')
            with patch.object(audit.base, 'estimate', side_effect=observations), patch.object(
                    planner, 'plan', side_effect=[dict(commands=[CMD]), dict(commands=[CMD+.01]),
                                                   dict(commands=[])]) as plan:
                result = audit._replay(frames, frames, None, None, GOAL, mode, None, (), [.01, .02])
            self.assertEqual(result[-1], 'planner stop')
            for k, call in enumerate(plan.call_args_list):
                self.assertEqual((call.args[5], len(call.args[-1])), (mode, k))
                for j, (before, cmd, after, impulse) in enumerate(call.args[-1]):
                    np.testing.assert_array_equal(before, observations[j])
                    np.testing.assert_array_equal(after, observations[j+1])
                    np.testing.assert_array_equal(cmd, CMD+.01*j)
                    self.assertAlmostEqual(impulse, .01*(j+1))


if __name__ == '__main__':
    unittest.main()
