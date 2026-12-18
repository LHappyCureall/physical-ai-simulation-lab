"""Synthetic tests for V26 geometry interventions and stop-aware auditing."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from implicit_lab import guard, guard_robot, guard_score as audit
from pose_lab.geometry import CELL
from spatial_lab import arm_score as base


CELLS = tuple(np.zeros((1, 2)) for _ in range(3))
STATE = np.tile([.45, 0., .116, 0., 0., 0., 1.], (3, 1))
STATE[1, 0] += .070
STATE[2, 1] -= .120
GOAL = np.array([.59, 0.])
CMD = np.array([.364, 0., .462, 0., .34])


def decision(distance):
    nominal = dict(commands=[CMD.tolist()], estimated_mass=.2, estimated_friction=.32,
                   hypotheses=[1.], evaluated=42)
    current = STATE.copy()
    current[1, 0] += distance

    def forecast(states, commands, layout, w, z):
        poses = states.copy()
        # The first simulated contact interpenetrates. The shorter prefixes avoid it.
        poses[:, 0, 0] += commands[:, 2]-.410
        return poses[:, None], {'rms': np.zeros((len(states), 1, 3))}

    with patch.object(guard.planner, 'plan', return_value=nominal), patch.object(
            guard.planner.search, 'update', return_value=(None, None)), patch.object(
                guard.planner, 'push', side_effect=forecast):
        return guard.plan(current, GOAL, 2, ((None,), {}), CELLS, 'guard',
                          [(STATE, CMD, current, .12)])


class GuardTests(unittest.TestCase):
    def test_goal_stencil_distinguishes_clear_endpoint_from_obstructed_path(self):
        from implicit_lab.geometry import probe
        report = probe(STATE, GOAL, CELLS)
        self.assertEqual(report['exact'],180)
        self.assertEqual(report['near'],4500)
        self.assertEqual(report['line'],0)
        self.assertEqual(report['shifted']['19.99'],4500)

    def test_swept_tiles_detect_intermediate_overlap_and_quaternion_sign(self):
        end = np.tile(STATE, (2, 1, 1))
        end[0, 0, 0] += .14
        end[1, 0, 0] += .01
        end[1, 0, 3:] *= -1.
        gap = guard._clearance(STATE, end, CELLS)
        self.assertAlmostEqual(gap[0, 0], -CELL)
        self.assertAlmostEqual(gap[1, 0], .06-CELL)
        self.assertTrue((gap[:, 1] > 0.).all())

    def test_rotated_corners_reduce_separation(self):
        end = STATE[None].copy()
        end[0, 0, 3:] = Rotation.from_euler('z', 45, degrees=True).as_quat()
        gap = guard._clearance(STATE, end, CELLS)
        self.assertAlmostEqual(gap[0, 0], .070-.5*CELL*(1+np.sqrt(2)))

    def test_prefix_preserves_path_and_nominal_is_first(self):
        command = CMD.copy()
        command[3] += .014
        choices = guard._options(command, STATE)
        np.testing.assert_array_equal(choices[0], command)
        np.testing.assert_allclose(choices[:, :2], np.tile(command[:2], (len(choices), 1)))
        self.assertTrue((np.diff(choices[:, 2]) < 0.).all())
        self.assertTrue((choices[1:, 4] >= .46).all())
        np.testing.assert_allclose(choices[:, 3], (choices[:, 2]-command[0])*.014/(command[2]-command[0]))

    def test_nominal_shortened_and_stopped_decisions_are_audited(self):
        for distance, choice in [(.012, 'nominal'), (0., 'shortened'), (.017, 'stop')]:
            d = decision(distance)
            audit._check_plan(json.loads(json.dumps(d, allow_nan=False)), d)
            self.assertEqual(audit._screen_info(d['screen'])['choice'], choice)
            self.assertEqual(len(d['commands']), int(choice != 'stop'))
            bad = deepcopy(d)
            bad['screen']['gap_m'][0][0] += .01
            with self.assertRaises(AssertionError):
                audit._check_plan(bad, d)

    def test_stop_after_probe_is_not_an_extra_stroke(self):
        frames = np.arange(2)
        probe = dict(commands=[CMD])
        stop = decision(.018)
        with patch.object(base, 'estimate', return_value=STATE), patch.object(
                guard, 'plan', side_effect=[probe, stop]):
            observed, decisions, actions, status = audit._replay(
                frames, frames, None, None, GOAL, 'guard', None, CELLS, [.12])
        self.assertEqual((len(observed), len(decisions), len(actions), status), (2, 2, 1, 'planner stop'))
        rows = [dict(strokes=1, distance_mm=[140., 85.], final_mm=85.,
                     screen=[audit._screen_info(stop['screen'])])]
        with patch.object(audit.original, '_mode_summary', return_value={}):
            result = audit._mode_summary(rows)
        self.assertEqual(result['screen']['stopped'], 1)
        self.assertEqual(result['completed_three'], 0)
        self.assertEqual(result['mean_progress_mm'], 55.)

    def test_probe_and_baselines_are_unchanged(self):
        for mode in guard_robot.MODES:
            with patch.object(guard.planner, 'plan', return_value={'commands': [CMD]}) as base_plan:
                output = guard.plan(STATE, GOAL, 3, (), CELLS, mode, [])
            self.assertNotIn('screen', output)
            self.assertEqual(base_plan.call_args.args[5], 'risk' if mode == 'guard' else mode)


if __name__ == '__main__':
    unittest.main()
