"""V40 per-tick safety, search telemetry and paired evaluation invariants."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from horizon_lab import score
from horizon_lab.score_metrics import calibration, forecast, measurements, paired
from sequence_lab.robot import protocol as old_protocol


def recording():
    state = np.zeros((7, 3, 13))
    state[..., 6] = 1.
    state[-1, 0, 0] = .010
    state[2, 1, 0] = .020
    state[3, 1, 0] = .029
    state[4:, 1, 0] = .012
    return dict(state=state, ticks=np.arange(0, 7, 2), goal=np.zeros(2), contact=np.zeros((6, 3, 3)))


def plan(stop=False):
    pose = np.zeros((3, 7))
    pose[:, 6] = 1.
    pose[:, 0] = [.37, .49, .62]
    commands = [[.43, 0., .49, 0., .39]]
    path = [pose.tolist()]
    peak = 20.1 if stop else 20.
    winner = dict(commands=commands, path=path, body=1, raw_peaks_mm=[[peak]]*5,
                  peak_mm=peak, feasible=not stop, q=.25, risk=.8, cost_m=.012)
    solver = dict(ticks=360, newton=5, pcg=9, diagonal=2, blocks=3,
                  fallback=0, unconverged=1, peak_residual=.001)
    trace = dict(h=1, cap=2, finalists=[winner], body=1, selected=0, route='move',
                 q=.25, risk=.8, peak_mm=peak, levels=[dict(h=1, proposed=1, safe=1, verified=1)],
                 solver=solver)
    if stop:
        trace.update(body=None, selected=None, q=None, risk=None, peak_mm=None, route='stop')
    decision = dict(commands=[] if stop else commands, predicted=path, cost_m=.012,
                    evaluated=6, horizon=trace, planning_ms=201. if stop else 200.)
    return decision, pose, [np.zeros((1, 2)) for _ in range(3)]


class TestHorizonScore(unittest.TestCase):
    def test_reset_relative_breach_persists_after_recovery(self):
        z = recording()
        outcome, rows = measurements(z)
        self.assertTrue(outcome['endpoint_success'])
        self.assertFalse(outcome['success'])
        self.assertEqual(outcome['first_breach_tick'], 3)
        self.assertEqual(outcome['breach_ticks'], 1)
        self.assertEqual(rows[-1]['peak_mm'], 12.)
        self.assertEqual(rows[-1]['cumulative_peak_mm'], 29.)
        z['state'][3, 1, 0] = .020
        self.assertTrue(measurements(z)[0]['success'])
        z['state'][:, 2, 1] = .093
        z['state'][4, 2, 1] += .021
        self.assertFalse(measurements(z)[0]['endpoint_success'])

    def test_existing_physics_trace_fails_only_under_tick_rule(self):
        src = Path(__file__).resolve().parents[1]/'reference/sequence/extended/high/sequence-002.npz'
        with np.load(src, allow_pickle=False) as z:
            outcome, _ = measurements(z)
        self.assertEqual((outcome['success'], outcome['endpoint_success']), (False, True))
        self.assertAlmostEqual(outcome['peak_mm'], 20.27, places=2)
        self.assertAlmostEqual(outcome['max_endpoint_mm'], 19.97, places=2)

    def test_lateral_diagnostics_follow_the_goal_direction(self):
        z = recording()
        z['goal'] = np.array([0., .1])
        z['state'][-1, 0, :2] = [.012, .095]
        result, _ = measurements(z)
        self.assertAlmostEqual(result['longitudinal_mm'], -5.)
        self.assertAlmostEqual(result['transverse_mm'], -12.)
        self.assertAlmostEqual(result['final_mm'], 13.)

    def test_unique_pair_counts_across_stroke_boundary(self):
        z = recording()
        z['contact'][1:4, 0, 1] = z['contact'][1:4, 1, 0] = .01
        z['contact'][2, 1, 2] = z['contact'][2, 2, 1] = .02
        z['contact'][4, 1, 2] = z['contact'][4, 2, 1] = 1.e-8
        _, strokes = measurements(z)
        self.assertEqual([s['contact_onsets'] for s in strokes], [1, 1, 0])
        self.assertEqual([s['target_pair'] for s in strokes], [True, True, False])
        self.assertEqual([s['simultaneous'] for s in strokes], [False, True, False])

    def test_forecast_uses_so3_geodesic_and_xyz(self):
        actual = recording()['state'][0]
        pose = actual[:, :7].copy()
        pose[0, 3:] = [0., 0., np.sin(np.pi/6), np.cos(np.pi/6)]
        pose[0, :3] = [0., .004, .003]
        pose[1:, 3:] *= -1.
        result = forecast(pose, actual)
        self.assertAlmostEqual(result['target_error_mm'], 4.)
        self.assertAlmostEqual(result['target_xyz_mm'], 5.)
        self.assertAlmostEqual(result['target_error_deg'], 60.)
        self.assertAlmostEqual(result['neighbor_error_deg'], 0.)

    def test_probability_calibration_includes_end_bins(self):
        result = calibration([0., .01, .95, 1.], [0, 1, 1, 1])
        self.assertEqual([b['bin'] for b in result['bins']], [0, 9])
        self.assertAlmostEqual(result['brier'], (.99**2+.05**2)/4.)
        self.assertAlmostEqual(result['ece'], (.495+.025)/2)
        self.assertIsNone(calibration([], [])['brier'])
        for bad in ([-.1], [1.1], [np.nan], []):
            with self.assertRaises(ValueError):
                calibration(bad, [1])

    def test_search_stop_cost_counted_without_inventing_labels(self):
        outcome, strokes = measurements(recording())
        run, pose, inferred = plan()
        action = score._decision(run, 'full', 4, pose, inferred)
        action.update(**forecast(pose, pose), measured_peak_mm=29., pair_contact=True, consecutive=False)
        stop = score._decision(plan(stop=True)[0], 'full', 2, pose, inferred)
        self.assertIsNone(score._decision(dict(commands=[]), 'full', 2, pose, inferred))
        result = score._summary([dict(**outcome, strokes=strokes[:2], valid_poses=9, expected_poses=9,
                                      status='planner stop', planning_ms=[2., 200., 201.],
                                      searches=[action, stop])])
        self.assertEqual(result['search']['decisions'], 2)
        self.assertEqual(result['all_calls']['decisions'], 3)
        self.assertEqual(result['search']['over_200_ms'], 1)
        self.assertEqual(result['search_stops'], 1)
        self.assertEqual(result['risk']['n'], 1)
        self.assertAlmostEqual(result['risk']['brier'], .04)
        self.assertEqual(result['solver']['ticks'], 720)
        self.assertEqual(result['solver']['unconverged'], 2)

    def test_rejects_invalid_risk_stop_and_hidden_solver_work(self):
        run, pose, inferred = plan()
        trace = run['horizon']
        for bad in (dict(selected=None), dict(h=2), dict(peak_mm=20.1), dict(risk=1.5),
                    dict(levels=[dict(h=1, proposed=2, safe=1, verified=1)])):
            with self.assertRaises(ValueError):
                score._decision(dict(run, horizon=dict(trace, **bad)), 'full', 2, pose, inferred)
        trace['finalists'][0]['raw_peaks_mm'][0][0] = 22.
        with self.assertRaises(ValueError):
            score._decision(run, 'full', 2, pose, inferred)

    def test_disabled_physics_terms_are_not_risk_predictions(self):
        run, pose, inferred = plan()
        with self.assertRaises(ValueError):
            score._decision(run, 'physics', 2, pose, inferred)
        run['horizon'].update(q=0., risk=0.)
        run['horizon']['finalists'][0].update(q=0., risk=0.)
        self.assertIsNone(score._decision(run, 'physics', 2, pose, inferred)['risk'])

    def test_paired_contrast_ignores_unmatched_layouts(self):
        old = dict(success=False, final_mm=7., peak_mm=23., max_endpoint_mm=18.)
        new = dict(old, success=True, peak_mm=20.)
        rows = [dict(old=old, new=new)]*4 + [dict(new=old)]*30
        result = paired(rows, 'old', 'new')
        self.assertEqual((result['gained'], result['lost'], result['layouts']), (4, 0, 4))
        self.assertAlmostEqual(result['exact_mcnemar_p'], .125)
        self.assertEqual(result['peak_mm']['ci95'], [3., 3.])
        self.assertEqual(result['success']['improvement'], 1.)
        with self.assertRaises(ValueError):
            paired(rows, 'missing', 'new')

    def test_complete_unseen_layouts_and_frozen_ablation_split(self):
        seeds = {v[0] for k in ('robot', 'confirm', 'extended') for v in old_protocol(k)[1].values()}
        layouts = set()
        for block, expected in [('paired', 6), ('holdout', 48)]:
            modes, splits, source = score.protocol(block)
            self.assertEqual(modes, ('full',) if block == 'holdout' else ('v38', 'short', 'physics', 'full'))
            for split in ('low', 'high'):
                self.assertNotIn(splits[split][0], seeds)
                seeds.add(splits[split][0])
                self.assertEqual(len(source(split)), expected)
                layouts.update(x.tobytes() for x, _, _ in source(split))
        self.assertEqual(len(layouts), 108)
        meta = dict(split='low', block='paired', seed=score.protocol('paired')[1]['low'][0],
                    hz=240, stroke_budget=5, modes=['full'], recordings=['full-000'])
        with patch.object(score, 'read', return_value=meta), self.assertRaises(ValueError):
            score.evaluate('incomplete', 'paired', 'low')
