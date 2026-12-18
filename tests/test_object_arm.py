"""Tests for causal probe histories, matched populations and diagnostic calibration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from object_lab import arm_score as score


CELLS = tuple(np.array([[0., 0.], [.026, 0.]]) for _ in range(3))
POSE = np.tile([.44, .012, .116, 0., 0., 0., 1.], (3, 1))
GOAL = np.array([.5, .01])
CMD = np.array([.34, .01, .45, .03, .34])
PROPS = np.array([[.25, .31], [.2, .24], [.2, .37]])


def readback():
    template = np.tile(np.eye(3).reshape(1, 9)*.00025, (3, 1))
    meta = dict(base_mass_kg=[.125, .2, .2], base_inertia_kg_m2=template.tolist())
    template[0] *= 2
    values = dict(masses_kg=PROPS[:, 0].tolist(), friction=PROPS[:, 1].tolist(), inertias_kg_m2=template.tolist())
    return meta, values


class ObjectArmTests(unittest.TestCase):
    def test_no_future_pixels_or_contact_labels(self):
        frames = np.arange(4)
        poses = [POSE+.01*k for k in frames]
        proposals = [dict(commands=[CMD+.005*k, CMD+.1]) for k in range(3)]
        impulses = [.03, .06, .025]
        for mode in score.MODES:
            with patch.object(score, 'estimate', side_effect=poses) as camera, patch.object(
                    score, 'plan', side_effect=proposals) as planner:
                _, _, actions, status = score._replay(frames, frames, None, None, GOAL, mode, None, CELLS, impulses)
            self.assertEqual(status, 'budget')
            self.assertEqual(camera.call_count, 4)
            self.assertEqual(planner.call_count, 3)
            np.testing.assert_array_equal(actions, [CMD, CMD+.005, CMD+.010])
            for k, call in enumerate(planner.call_args_list):
                observed, goal, remaining, model, inferred, policy, history = call.args
                np.testing.assert_array_equal(observed, poses[k])
                np.testing.assert_array_equal(goal, GOAL)
                self.assertEqual(remaining, 3-k)
                self.assertIsNone(model)
                self.assertIs(inferred, CELLS)
                self.assertEqual(policy, mode)
                self.assertEqual(len(history), k)
                for j, (before, command, after, impulse) in enumerate(history):
                    np.testing.assert_array_equal(before, poses[j])
                    np.testing.assert_array_equal(command, actions[j])
                    np.testing.assert_array_equal(after, poses[j+1])
                    self.assertIsInstance(impulse, float)
                    self.assertEqual(impulse, impulses[j])

    def test_missing_vision_stops_policy_and_preserves_stroke(self):
        images = np.arange(2)
        with patch.object(score, 'estimate', side_effect=[POSE, POSE*np.nan]), patch.object(
                score, 'plan', return_value=dict(commands=[CMD, CMD+.03])) as planner:
            _, _, actions, status = score._replay(images, images, None, None, GOAL, 'fixed', None, CELLS, [.01])
        self.assertEqual(planner.call_count, 1)
        self.assertEqual(status, 'lost pose')
        np.testing.assert_array_equal(actions, CMD[None])

    def test_scalar_impulse_aggregation_uses_disjoint_intervals(self):
        ticks = np.array([0, 2, 3])
        contacts = np.array([[.05, .04, 0.], [0., 0., .02], [.1, 0., .03]])
        np.testing.assert_allclose(score._hand_impulses(ticks, contacts), [.11, .13])
        np.testing.assert_allclose(score._hand_impulses(ticks, contacts[:, ::-1]), [.11, .13])
        with self.assertRaises(ValueError):
            score._hand_impulses(np.array([0, 2, 2, 3]), contacts)
        with self.assertRaises(ValueError):
            score._hand_impulses(ticks, -contacts)

    def test_hidden_properties_are_scored_after_first_stroke_only(self):
        trials = [dict(estimated_mass=x, estimated_friction=y)
                  for x, y in ((.1, .5), (.2, .29), (.25, .31))]
        result = score._properties(trials, PROPS)
        self.assertAlmostEqual(result['mass_error_kg'], .05)
        self.assertAlmostEqual(result['friction_error'], .02)
        self.assertIsNone(score._properties(trials[:1], PROPS)['mass_error_kg'])
        meta, logged = readback()
        score._physical_readback(meta, logged, PROPS)
        logged['inertias_kg_m2'][0][0] *= .5
        with self.assertRaises(AssertionError):
            score._physical_readback(meta, logged, PROPS)

    def test_radial_calibration_and_invalid_sigma(self):
        sensors = [dict(predicted_target_xy_mm=x, sigma_mm=y) for x, y in ((3, 4), (4, 1), (6, None))]
        result = score._calibration(sensors)
        self.assertEqual(result['strokes'], 2)
        self.assertEqual(result['within_sigma'], 1)
        self.assertEqual(result['within_two_sigma'], 1)
        self.assertAlmostEqual(result['predicted_rms_mm'], np.sqrt(8.5))
        self.assertAlmostEqual(result['observed_rms_mm'], np.sqrt(12.5))
        with self.assertRaises(ValueError):
            score._check_plan(dict(commands=[], sigma_mm=-1.), dict(commands=[], sigma_mm=-1.))

    def test_replay_one_stroke_receipt_and_telemetry(self):
        phase = np.array([0, 1]+[2]*81+[3, 4, 5])
        n = len(phase)
        frames = np.arange(2)
        meta, props = readback()
        z = dict(hz=240, initial=POSE, goal=GOAL, ticks=np.array([0, n]), actions=CMD[None],
                 phase=phase, q=np.zeros((n+1, 9)), tcp=np.zeros((n+1, 3)), state=np.zeros((n+1, 3, 13)),
                 command_id=np.zeros(n, int), contact=np.zeros((n, 3, 3)), paddle=np.zeros((n, 3)),
                 rgb=frames, depth=frames, observed=np.stack((POSE, POSE)), K=np.eye(3), T=np.eye(4))
        z['state'][..., :7] = POSE
        z['state'][-1, 0, 0] += .004
        z['q'][4, 0] = .2
        z['paddle'][8, 0] = .07
        z['contact'][9, 2, 0] = z['contact'][9, 0, 2] = .05
        plans = [dict(commands=[CMD.tolist()], predicted=[POSE.tolist()], evaluated=1, cost_m=.012, sigma_mm=5.),
                 dict(commands=[], reason='stop', estimated_mass=.19, estimated_friction=.29)]
        log = dict(split='dev', case=0, mode='risk', plans=plans, status='planner stop',
                   planner_ticks=[0, n], ticks=[0, n], actions=[CMD.tolist()], properties=props, hand_impulse_Ns=[.07],
                   paddle_Ns=z['paddle'].sum(0).tolist(), contact_Ns=z['contact'].sum(0).tolist())
        with TemporaryDirectory() as folder:
            src = Path(folder)
            np.savez(src/'risk-000.npz', **z)
            (src/'risk-000.json').write_text(json.dumps(log), encoding='utf8')
            with patch.object(score, 'estimate', return_value=POSE), patch.object(score, 'plan', side_effect=plans):
                row, _, _ = score._trial(src, 'dev', 0, 'risk', POSE, GOAL, None, z['K'], z['T'], CELLS, PROPS, meta)
        self.assertAlmostEqual(row['final_mm'], np.hypot(56., 2.))
        summary = score._mode_summary([row])
        self.assertEqual(summary['strokes_with_target'], 1)
        self.assertEqual(summary['first_with_target'], 1)
        self.assertEqual(summary['strokes_with_pair'], 1)
        self.assertAlmostEqual(summary['contact_Ns'], .05)
        self.assertAlmostEqual(summary['predicted_target_xyz_mm'], 4.)
        self.assertAlmostEqual(summary['mass_mae_kg'], .06)
        self.assertEqual(summary['calibration']['within_sigma'], 1)
        self.assertEqual(summary['after_probe_calibration']['strokes'], 0)
        self.assertEqual(summary['stopped'], 1)


if __name__ == '__main__':
    unittest.main()
