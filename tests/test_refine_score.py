"""V42 endpoint, matched trial, servo evidence and timing invariants."""
import unittest
from unittest.mock import patch

import numpy as np

from refine_lab import score
from refine_lab.score_metrics import indices, latency_interval, outcome, paired, step_error, timing


def trial():
    state = np.zeros((7, 3, 13))
    state[..., 6] = 1.
    state[0, 0, :2] = [.1, 0.]
    state[1:, 0, :2] = [.1, .1]
    state[-1, 0, :2] = [.112, .095]
    state[3, 2, 0] = .021
    return dict(state=state, ticks=np.arange(0, 7, 2), goal=np.array([.1, .1]), contact=np.zeros((6, 3, 3)))


def capture():
    pose = trial()['state'][0, :, :7]
    phase = np.repeat([2, 0, 2, 3], [100, 10, 80, 10])
    return dict(ticks=[0, 100, 200], actions=np.zeros((2, 5)), phase=phase,
                state=np.repeat(pose[None], 201, axis=0),
                rgb=np.empty((3, 5, 4, 3)), depth=np.empty((3, 5, 4)),
                servo_ticks=np.array([158, 174]), servo_delta=np.array([[0., 0.], [.002, .004]]),
                servo_rgb=np.zeros((2, 5, 4, 3)), servo_depth=np.zeros((2, 5, 4)),
                servo_pose=np.stack([pose, pose]), servo_ms=np.array([2., 3.]))


class TestRefineScore(unittest.TestCase):
    def test_final_error_axis_and_recovered_breach(self):
        z = trial()
        row, strokes, _ = outcome(z)
        self.assertAlmostEqual(row['transverse_mm'], -12.)
        self.assertAlmostEqual(row['abs_longitudinal_mm'], 5.)
        self.assertAlmostEqual(strokes[-1]['transverse_mm'], -12.)
        self.assertTrue(row['near_miss'])
        self.assertTrue(row['left_goal'])
        self.assertFalse(row['success'])
        z['state'][-1, 0, :2] = [.1, .1]
        recovered, _, _ = outcome(z)
        self.assertTrue(recovered['endpoint_success'])
        self.assertFalse(recovered['success'])
        self.assertEqual(recovered['first_breach_tick'], 3)
        z['state'][3, 2, 0] = .020
        self.assertTrue(outcome(z)[0]['success'])

    def test_prediction_yaw_wrap_and_sign(self):
        actual = trial()['state'][0]
        predicted = actual[:, :7].copy()
        a = np.deg2rad(179.)/2
        actual[0, 5:7] = [np.sin(a), np.cos(a)]
        predicted[0, 5:7] = [-np.sin(a), np.cos(a)]
        predicted[1:, 3:7] *= -1
        predicted[0, :2] += [.003, .004]
        result = step_error(predicted, actual, np.array([-1., 0.]))
        self.assertAlmostEqual(result['target_yaw_deg'], 2.)
        self.assertAlmostEqual(result['target_error_deg'], 2.)
        self.assertAlmostEqual(result['neighbor_yaw_deg'], 0.)
        self.assertAlmostEqual(result['target_error_mm'], 5.)
        self.assertAlmostEqual(result['transverse_error_mm'], 3.)

    def test_servo_tick_alignment_missed_target_and_separate_cost(self):
        z = capture()
        z['servo_pose'][1, 0] = np.nan
        plans = [{}, dict(horizon=dict(body=0))]
        with patch.object(score, 'estimate', side_effect=z['servo_pose']):
            result = score._servo(z, 'full', plans, (None, None, None))
        summary = score._servo_summary([dict(servo=result)])
        self.assertEqual((summary['valid_poses'], summary['target_poses']), (5, 1))
        self.assertEqual(summary['sampled_strokes'], 1)
        self.assertEqual(summary['changed_strokes'], 1)
        self.assertAlmostEqual(summary['max_correction_mm'], np.sqrt(20.))
        self.assertEqual(summary['registration_and_feedback']['median_ms'], 2.5)
        with self.assertRaises(AssertionError):
            score._servo(z, 'blind', plans, ())
        z['servo_ticks'][0] -= 1
        with self.assertRaises(AssertionError):
            score._servo(z, 'full', plans, ())

    def test_rejects_invalid_servo_and_missing_inputs(self):
        for key, value in (('servo_delta', [[.008, .008], [0., 0.]]),
                           ('servo_ms', [4., np.nan]), ('servo_pose', [])):
            z = capture()
            z[key] = np.asarray(value)
            with self.assertRaises(ValueError):
                score._servo(z, 'full', [{}, dict(horizon=dict(body=0))], ())
        z = capture()
        for key in list(z):
            if key.startswith('servo_'):
                z[key] = np.array([])
        for mode in ('v38', 'blind'):
            self.assertEqual(score._servo(z, mode, [{}, {}], ()), [])
        self.assertEqual(score._servo(z, 'full', [{}, dict(horizon=dict(body=1))], ()), [])

    def test_complete_matched_resets_and_stratified_bootstrap(self):
        old = dict(success=False, final_mm=9., peak_mm=21., abs_transverse_mm=8., abs_longitudinal_mm=4.)
        new = dict(old, success=True, peak_mm=16., abs_transverse_mm=7.)
        cases = [dict(case=i, split='low', a=old, b=new) for i in range(4)]
        cases += [dict(case=i, split='high', a=new, b=new) for i in range(4)]
        draws = indices(cases)
        np.testing.assert_array_equal((draws < 4).sum(1), np.full(len(draws), 4))
        contrast = paired(cases, 'a', 'b', draws)
        self.assertEqual(contrast['exact_mcnemar_p'], .125)
        self.assertEqual(contrast['success']['ci95'], [.5, .5])
        self.assertEqual(contrast['breach']['improvement'], .5)
        self.assertEqual(contrast['target_hit']['improvement'], 0.)
        self.assertEqual(contrast['abs_transverse_mm']['improvement'], .5)
        for extra in (cases[0], dict(case=4, split='high', a=old)):
            with self.assertRaises(ValueError):
                paired(cases+[extra], 'a', 'b')

    def test_timing_is_strict_and_pooled_per_search(self):
        self.assertFalse(timing([150.])['p95_under_150_ms'])
        self.assertTrue(timing([149.9])['p95_under_150_ms'])
        self.assertIsNone(timing([])['p95_under_150_ms'])
        with self.assertRaises(ValueError):
            timing([np.nan])
        rows = [dict(searches=[dict(planning_ms=t) for t in group]) for group in ([1.], [3., 100.])]
        draws = np.array([[0, 0], [1, 0], [1, 1]])
        expected = np.percentile([1., np.percentile([1., 3., 100.], 95), 100.], [2.5, 97.5])
        np.testing.assert_allclose(latency_interval(rows, draws), expected)
        rows[0]['searches'].clear()
        self.assertIsNone(latency_interval(rows, draws))

    def test_disjoint_complete_protocol_no_single_controller_publication(self):
        self.assertEqual(score._independence(), 120+104+12)
        modes, splits, source = score.protocol('paired')
        self.assertEqual(modes, ('v38', 'full'))
        self.assertEqual(len(source('low')), 52)
        meta = dict(split='low', block='paired', seed=splits['low'][0],
                    hz=240, servo_hz=15, stroke_budget=5, modes=['full'], recordings=['full-000'])
        with patch.object(score, 'read', return_value=meta), self.assertRaises(ValueError):
            score.evaluate('partial', 'paired', 'low')
