"""Separate measured displacement, route intention and timing on paired V38 layouts."""
import unittest
from unittest.mock import patch

import numpy as np

from reach_lab.robot import CONFIRM, LATERAL, SPLITS
from sequence_lab import score


def counts():
    return dict(ticks=120, newton=35, pcg=87, blocks=32, diagonal=3, fallback=0,
                unconverged=1, peak_residual=.003)


def trajectory():
    x = np.zeros((7, 3, 13))
    x[..., 6] = 1.
    x[-1, 0, 0] = .010
    x[2, 1, 1] = .020
    x[3, 1, 1] = .028
    x[4:, 1, 1] = .013
    return x


def trial():
    result = score._outcome(trajectory(), np.arange(0, 7, 2), np.zeros(2))
    metrics = dict(target_error_mm=.3, neighbor_error_mm=2., solver=counts(), horizon=2)
    return dict(**result, planning_ms=[240., 200., 201., 3.],
                sensors=[{}, dict(route='detour', planning_ms=200., **metrics, measured_detour=False,
                                  move_options=2, shortlisted_moves=0),
                         dict(route='move', planning_ms=201., **metrics, measured_detour=False,
                              move_options=3, shortlisted_moves=1,
                              move=dict(displacement_mm=7., turn_deg=3., impulse_Ns=.012))],
                valid_poses=12, expected_poses=12, strokes=3, status='planner stop')


class TestSequenceScore(unittest.TestCase):
    def test_preserves_ordinary_benchmark_and_distinct_seeds(self):
        previous = [SPLITS, CONFIRM, LATERAL]
        studies = [score.protocol(k)[1] for k in score.BLOCKS]
        seeds = [s[0] for block in previous+studies for s in block.values()]
        self.assertEqual(len(seeds), len(set(seeds)))
        for block in studies:
            for split in ('low', 'high'):
                self.assertEqual(block[split][1:], SPLITS[split][1:])
        self.assertEqual([score.budget(k) for k in ('robot', 'confirm', 'extended')], [3, 3, 5])

    def test_earlier_displacement_still_counts_after_recovery(self):
        x = trajectory()
        ticks = np.arange(0, 7, 2)
        result = score._outcome(x, ticks, np.zeros(2))
        self.assertTrue(result['success'])
        self.assertFalse(result['peak_success'])
        self.assertEqual(result['max_endpoint_mm'], 20.)
        self.assertEqual(result['peak_mm'], 28.)
        x[2, 2, 0] = .02001
        self.assertFalse(score._outcome(x, ticks, np.zeros(2))['success'])
        x[2, 2, 0] = 0.
        x[-1, 0, 0] += .00001
        self.assertFalse(score._outcome(x, ticks, np.zeros(2))['success'])

    def test_motion_measured_from_start_of_stroke_for_intended_body(self):
        sensor = np.zeros((6, 3))
        sensor[:2, 1] = .009
        sensor[2:4, 2] = .05
        sensor[2:4, 1] = .006
        x = trajectory()
        x[4, 1, 5:7] = [np.sin(np.pi/8), np.cos(np.pi/8)]
        z = dict(ticks=np.arange(0, 7, 2), state=x, paddle=sensor)
        measured = score._measure_move(z, 1, 1)
        self.assertAlmostEqual(measured['displacement_mm'], 7.)
        self.assertAlmostEqual(measured['turn_deg'], 45.)
        self.assertAlmostEqual(measured['impulse_Ns'], .012)

    def test_search_clock_excludes_probe_and_stops_without_losing_trials(self):
        row = trial()
        early = dict(row, strokes=0, sensors=[], planning_ms=[1.], valid_poses=3,
                     expected_poses=3, final_mm=112., success=False)
        output = score._summary([row, early])
        self.assertEqual(output['trials'], 2)
        self.assertEqual(output['successes'], 1)
        self.assertEqual(output['peak_successes'], 0)
        self.assertEqual(output['search']['decisions'], 2)
        self.assertEqual(output['search']['over_200_ms'], 1)
        self.assertEqual(output['search']['max_ms'], 201.)
        self.assertEqual(output['post_probe']['decisions'], 3)
        self.assertEqual(output['all_calls']['decisions'], 5)
        self.assertEqual(output['routes'], {'move': 1, 'detour': 1})
        self.assertEqual(output['planned_detours_realized'], 0)
        self.assertEqual(output['moves']['with_option'], 2)
        self.assertEqual(output['moves']['with_finalist'], 1)
        self.assertEqual(output['moves']['contacts'], 1)
        self.assertEqual(output['solver']['ticks'], 240)
        self.assertEqual(output['solver']['unconverged'], 2)
        self.assertEqual(output['solver']['peak_residual'], .003)
        self.assertIsNone(score._summary([early])['search']['p95_ms'])

    def test_rejects_missing_stop_wrong_actions_and_invalid_times(self):
        cmd = [.38, 0., .42, 0., .36]
        z = dict(ticks=np.array([0, 100]), actions=np.array([cmd]), observed=np.zeros((2, 3, 7)))
        log = dict(status='planner stop', planner_ticks=[0, 100],
                   plans=[dict(planning_ms=2., commands=[cmd]), dict(planning_ms=1., commands=[])])
        score._check_log(z, log, 5)
        with self.assertRaises(ValueError):
            score._check_log(z, dict(log, plans=log['plans'][:-1]), 5)
        with self.assertRaises(AssertionError):
            score._check_log(dict(z, actions=z['actions']+.001), log, 5)
        for invalid in (True, 0, -1., np.nan, np.inf):
            log['plans'][0]['planning_ms'] = invalid
            with self.assertRaises(ValueError):
                score._check_log(z, log, 5)

    def test_move_label_solver_counts_and_ablation_constraints(self):
        trace = dict(body=1, route='move', solver=counts())
        plan = dict(sequence=trace, commands=[[.38, 0., .42, 0., .4]])
        self.assertEqual(score._decision(plan, 'sequence', 2)['body'], 1)
        with self.assertRaises(ValueError):
            score._decision(plan, 'target', 2)
        for bad in (dict(body=0), dict(route='direct'), dict(solver=dict(counts(), ticks=121)),
                    dict(solver=dict(counts(), newton=34)), dict(solver=dict(counts(), unconverged=121))):
            with self.assertRaises(ValueError):
                score._decision(dict(plan, sequence=dict(trace, **bad)), 'sequence', 2)

    def test_finalist_geometry_and_solver_budget_include_nominal_screen(self):
        state = np.zeros((3, 7))
        state[:, 6] = 1.
        state[:, 0] = [.37, .49, .62]
        inferred = [np.zeros((1, 2)) for _ in range(3)]
        command = [.43, 0., .49, 0., .39]
        trace = dict(body=1, bodies=[1], selected=0, objective_m=[.01], queues=[[command]],
                     paths=np.tile(state, (1, 5, 1, 1, 1)), first_choices=1, expanded=0,
                     screened=1, nominal_hits=0, move_options=1, solver=dict(counts(), ticks=360))
        plan = dict(sequence=trace, commands=[command], predicted=[state], evaluated=6, cost_m=.01)
        self.assertEqual(score._check_shortlist(plan, 'sequence', state, inferred), (1, 1))
        for bad in (dict(body=0, bodies=[0]), dict(move_options=0),
                    dict(solver=dict(counts(), ticks=300))):
            with self.assertRaises(ValueError):
                score._check_shortlist(dict(plan, sequence=dict(trace, **bad)), 'sequence', state, inferred)

    def test_detour_intention_can_miss_threshold_during_execution(self):
        state = trajectory()
        state[0, 1, :2] = [.100, -.055]
        state[2, 0, :2] = [.050, .009]
        z = dict(state=state, observed=state[:, :, :7], ticks=np.arange(0, 7, 2), goal=np.array([.1, 0.]))
        prior = state[2, :, :7].copy()
        prior[0, 1] = .014
        step = dict(horizon=2, body=0, route='detour')
        result = score._forecast(dict(predicted=[prior]), step, z, 0)
        self.assertFalse(result['measured_detour'])
        self.assertAlmostEqual(result['target_error_mm'], 5.)
        with self.assertRaises(ValueError):
            score._forecast(dict(predicted=[prior]), dict(step, route='direct'), z, 0)

    def test_paired_success_counts_exclude_extended_block(self):
        hit = trial()
        miss = dict(hit, success=False, final_mm=12.)
        def study(block, n):
            return dict(cases=[{m: (hit if m == 'sequence' else miss)
                                for m in score.protocol(block)[0]} for _ in range(n)])
        results = score.summarize(dict(robot=study('robot', 3), confirm=study('confirm', 1),
                                       extended=study('extended', 6)))
        paired = results['ordinary']['paired']['v36_vs_sequence']
        self.assertEqual((paired['gained'], paired['lost']), (4, 0))
        self.assertEqual(paired['exact_mcnemar_p'], .125)
        self.assertEqual(paired['final_mm']['ci95'], [2., 2.])
        self.assertEqual(results['all_runs']['trials'], 26)
        self.assertEqual(results['sequence_runs']['trials'], 10)
        self.assertNotIn('successes', results['all_runs'])

    def test_partial_manifest_never_accepted_by_publication(self):
        meta = dict(split='low', seed=score.protocol('robot')[1]['low'][0], block='robot',
                    hz=240, stroke_budget=3, modes=['sequence'], recordings=['sequence-000'])
        with patch.object(score, 'read', return_value=meta), self.assertRaises(ValueError):
            score.evaluate('unpublished', 'robot', 'low')
