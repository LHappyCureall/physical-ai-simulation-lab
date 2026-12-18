"""Tests for paired trial counts, replay from pixels and contact evidence."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab import arm_score as score


CMD = np.array([.34, .01, .45, .03, .34])


class ArmScoreTests(unittest.TestCase):
    def test_quaternion_sign_and_3d_error(self):
        actual = np.zeros((1, 3, 7))
        actual[:, :, -1] = 1.
        observed = -actual.copy()
        observed[0, 1, 3:] = Rotation.from_euler('x', 130., degrees=True).as_quat()
        observed[0, 1, 1:3] = .003, .004
        observed[0, 2] = np.nan
        errors = score._pose_error(observed, actual)
        np.testing.assert_allclose(errors, [[0., 0.], [5., 130.]], atol=1.e-10)

    def test_pair_counts_and_stop_denominators(self):
        seq = np.tile(CMD, (3, 1))
        actual = seq.copy()
        actual[0, 0] += .00005
        actual[1, 4] = .46
        actual[2, 2] += .002
        def pair(i, a, b, first, second):
            results = {'open': {'final_mm': a}, 'closed': {'final_mm': b}}
            return score._pair(i, [0., 0.], results, dict(open=first, closed=second))
        rows = [pair(0, 20., 10., seq, actual), pair(1, 12., 16., seq, seq[:0]),
                pair(2, 5., 5., seq, seq[:2])]
        paired = score._paired(rows)
        self.assertEqual([paired[k] for k in ('wins', 'losses', 'ties')], [1, 1, 1])
        self.assertEqual(paired['improvement_mm'], 2.)
        self.assertEqual(paired['first_matching'], 2)
        self.assertEqual(paired['comparable_first'], 2)
        self.assertEqual(paired['changed_after_first'], 2)
        self.assertEqual(paired['compared_after_first'], 3)
        self.assertEqual(paired['layouts_changed'], 1)
        self.assertEqual(score._paired(rows), paired)
        self.assertEqual(score._paired(rows[:1])['ci95_mm'], [10., 10.])
        stopped = [dict(final_mm=f, status=k, sensors=[], planner_calls=0, changed_vs_initial=0)
                   for f, k in [(10., 'planner stop'), (20., 'lost pose'), (60., 'lost pose')]]
        result = score._summary(stopped)
        self.assertEqual(result['within_10_mm'], 1)
        self.assertEqual(result['within_20_mm'], 2)
        self.assertEqual(result['mean_final_mm'], 30.)
        self.assertEqual([result[k] for k in ('lost', 'stopped', 'strokes')], [2, 1, 0])

    def test_causal_replay_uses_only_available_pixels(self):
        poses = [np.full((3, 7), x) for x in (1., 2., np.nan)]
        decisions = [dict(commands=[CMD, CMD]), dict(commands=[CMD+.01])]
        frames = np.arange(3)
        with patch.object(score, 'estimate', side_effect=poses), patch.object(
                score, 'plan', side_effect=decisions) as planner:
            _, _, actions, status = score._replay(frames, frames, None, None, [0, 0], 'closed', None)
            self.assertEqual(status, 'lost pose')
            self.assertEqual(planner.call_count, 2)
            np.testing.assert_array_equal(actions, [CMD, CMD+.01])
            for k, call in enumerate(planner.call_args_list):
                np.testing.assert_array_equal(call.args[0], poses[k])
                self.assertEqual(call.args[2], 3-k)
        with patch.object(score, 'estimate', side_effect=poses), patch.object(
                score, 'plan', side_effect=decisions) as planner:
            _, _, actions, status = score._replay(frames, frames, None, None, [0, 0], 'open', None)
            self.assertEqual(status, 'planner stop')
            self.assertEqual(planner.call_count, 1)
            np.testing.assert_array_equal(actions, [CMD, CMD])

    def test_different_action_or_duration_is_rejected(self):
        for column in [0, 4]:
            other = CMD.copy()
            other[column] += .001
            with self.assertRaises(ValueError):
                score._check_decision(dict(commands=[CMD]), dict(commands=[other]))

    def test_evidence_counts_symmetric_sensor_pair_once(self):
        phase = np.array([0, 1]+[2]*81+[3, 4, 5])
        n = len(phase)
        z = dict(hz=240, ticks=np.array([0, n]), actions=CMD[None], phase=phase,
                 q=np.zeros((n+1, 9)), tcp=np.zeros((n+1, 3)), state=np.zeros((n+1, 3, 13)),
                 command_id=np.zeros(n, int), contact=np.zeros((n, 3, 3)), paddle=np.zeros((n, 3)))
        z['q'][10, 1] = .05
        z['contact'][10, 0, 2] = z['contact'][10, 2, 0] = .08
        z['paddle'][9, 0] = .05
        log = dict(ticks=[0, n], actions=[CMD], paddle_Ns=z['paddle'].sum(0), contact_Ns=z['contact'].sum(0))
        row, = score._evidence(z, log)
        self.assertEqual(row['contact_Ns'], .08)
        self.assertEqual(row['target_Ns'], .05)
        z['paddle'][9, 0] = 0.
        with self.assertRaises(AssertionError):
            score._evidence(z, log)


if __name__ == '__main__':
    unittest.main()
