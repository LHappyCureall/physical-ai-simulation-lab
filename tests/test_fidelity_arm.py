"""CPU tests of the V34 shortlist, solver traces, timings and drift scoring."""
from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import fidelity_lab
from fidelity_lab import arm_score as audit
from fidelity_lab.robot import (FINAL, FOLLOWUP, MODES, MORE, REFIT, SPLITS, arm_layout,
                                followup_robot, refit_robot, robot)
from pose_lab.geometry import CELL
from shooting_lab import robot as previous


STATE, GOAL, _ = robot('dev')[0]
LAYOUT = arm_layout('dev')


def _fixture(h=2, wide=False):
    queues = np.tile([.36, 0., .45, 0., .41], (32, h, 1))
    queues[:, 0, 2] += np.arange(32)*.001
    predictions = np.tile(STATE, (32, 5, h, 1, 1))
    predictions[:, :, 0, 1, 0] += np.arange(32)[:, None]*.001
    first = dict(queues=queues.tolist(), paths=predictions.tolist(), selected=0)
    proposal = dict(coupled=first, shooting=dict(warm_start=h == 1))
    ids = list(range(24//h)) if wide else [0, 1, 2, 3, 5, 7]
    raw, winner = predictions[ids], 4
    raw[..., 1, 0] += .008
    final = raw.copy()
    final[..., 1, 0] -= .003
    solver = dict(ticks=len(ids)*5*h*60, newton=27, pcg=101, blocks=8, diagonal=19, fallback=1,
                  unconverged=0, peak_residual=1.e-5)
    review = dict(proposal=proposal, raw=raw.tolist(), solver=solver, ids=ids,
                  bias_mm=[[0., 0.], [-3., 0.], [0., 0.]])
    trace = dict(queues=queues[ids].tolist(), selected=winner, paths=final.tolist())
    return dict(commands=trace['queues'][winner], coupled=trace, review=review, planning_ms=123.)


def _refit(index=23):
    record = _fixture(1, wide=True)
    review, trace = record['review'], record['coupled']
    review['ids'] = review['ids'][:6]
    extra = np.tile(STATE[:, :3], (18, 1, 1))
    extra[:, 1, 0] += .002*np.arange(1, 19)
    review['extra_fast'] = extra.tolist()
    for queue in trace['queues'][6:]:
        queue[0][2] -= .025
    trace['selected'] = index
    record['commands'] = deepcopy(trace['queues'][index])
    return record


class FidelityArmTests(unittest.TestCase):
    def test_distinct_reset_seeds_and_shared_shapes(self):
        seen = set()
        for split, seed in zip(('dev', 'low', 'high'), (34061, 34062, 34063)):
            self.assertEqual(SPLITS[split][0], seed)
            radii = [np.linalg.norm(c, axis=1).max()+CELL/np.sqrt(2.) for c in arm_layout(split)]
            for (s, _, _), (other, _, _) in zip(robot(split), previous.robot(split)):
                self.assertFalse(np.array_equal(s, other))
                gap = np.linalg.norm(s[:, None, :2]-s[None, :, :2], axis=-1)-np.add.outer(radii, radii)
                self.assertGreater((gap+np.eye(3)).min(), .01)
                seen.add(s.tobytes())
            self.assertEqual(FOLLOWUP[split][0], seed+10)
            seen.update(s.tobytes() for s, _, _ in followup_robot(split))
            self.assertEqual(REFIT[split][0], seed+20)
            seen.update(s.tobytes() for s, _, _ in refit_robot(split))
        self.assertEqual(len(seen), 45)

    def test_refit_preserves_original_ids_and_replays_generated_finalists(self):
        record = _refit()
        review = record['review']
        raw, solver = audit._evidence(review, 1, 'refit')
        self.assertEqual(raw.shape, (24, 5, 1, 3, 7))
        self.assertEqual(solver['ticks'], 7200)
        with patch.object(audit.fast, '_check_plan'), patch.object(audit.fast, '_compare_full'):
            audit._check_plan(_fixture(2), _fixture(2), mode='refit')
            audit._check_plan(record, deepcopy(record), mode='refit')
            audit._check_review(record, deepcopy(record), recomputed=True, mode='refit')
            replay = deepcopy(record)
            replay['review']['extra_fast'][17][1][0] += .01
            with self.assertRaises(AssertionError):
                audit._check_review(record, replay, mode='refit')
            replay = deepcopy(record)
            replay['coupled']['queues'][6][0][2] -= .005
            with self.assertRaises(AssertionError):
                audit._check_review(record, replay, mode='refit')
        for bad in [_fixture(1)['review'], dict(review, extra_fast=review['extra_fast'][:17]),
                    dict(review, ids=list(range(24))), dict(review, raw=raw[:6]),
                    dict(review, solver=dict(solver, ticks=1800))]:
            with self.assertRaises(ValueError):
                audit._evidence(bad, 1, 'refit')

    def test_refit_matches_fast_forecast_for_original_and_generated_pushes(self):
        states = np.tile(STATE, (2, 1, 1))
        z = dict(ticks=[0, 1], state=states, observed=states)
        for i, mm in [(0, 0.), (5, 5.), (6, 2.), (23, 36.)]:
            sensor = dict(neighbor_peak_mm=0.)
            with patch.object(audit.fast, '_stroke'):
                audit._stroke(sensor, _refit(i), z, 0)
            result = sensor['review']
            self.assertEqual(result['changed_queue'], i != 0)
            self.assertEqual(result['changed_push'], i != 0)
            self.assertAlmostEqual(result['forecasts']['fast']['drift_mm'], mm)

    def test_wide_keeps_constant_verifier_work_per_search(self):
        for h, size in ((1, 24), (2, 12)):
            record = _fixture(h, wide=True)
            review = record['review']
            raw, solver = audit._evidence(review, h, 'wide')
            self.assertEqual(raw.shape, (size, 5, h, 3, 7))
            self.assertEqual(solver['ticks'], 7200)
            with patch.object(audit.fast, '_check_plan'), patch.object(audit.fast, '_compare_full'):
                audit._check_plan(record, deepcopy(record), mode='wide')
                audit._check_review(record, deepcopy(record), recomputed=True, mode='wide')
            with self.assertRaises(ValueError):
                audit._check_review(record, record, mode='full')
            with self.assertRaises(ValueError):
                audit._evidence(_fixture(h)['review'], h, 'wide')
            with self.assertRaises(ValueError):
                audit._evidence(dict(review, solver=dict(solver, ticks=3600)), h, 'wide')

    def test_wide_decision_passes_all_candidates_to_reranking(self):
        record = _fixture(2, wide=True)
        controller = Mock()
        proposal = record['review']['proposal']
        inputs = (STATE, GOAL, 2, None, LAYOUT, 'wide', [(STATE, np.zeros(5), STATE, .04)])
        with patch.object(fidelity_lab, 'planner', controller, create=True), patch.object(
                audit.fast, '_from_paths', return_value=proposal), patch.object(audit.fast, '_seeds'):
            audit._decision(record, inputs, None)
        args = controller.rerank.call_args.args
        self.assertEqual(args[5], 'wide')
        self.assertEqual(args[7].shape, (12, 5, 2, 3, 7))

    def test_solver_counts_shortlist_and_raw_poses(self):
        for h in (1, 2):
            review = _fixture(h)['review']
            raw, solver = audit._evidence(review, h)
            self.assertEqual(raw.shape, (6, 5, h, 3, 7))
            for name, bad in [('blocks', 7), ('ticks', 0), ('unconverged', -1), ('pcg', 1.2),
                              ('peak_residual', float('inf')), ('fallback', 3601)]:
                with self.assertRaises(ValueError):
                    audit._evidence(dict(review, solver=dict(solver, **{name: bad})), h)
            with self.assertRaises(ValueError):
                audit._evidence(dict(review, ids=[0]*6), h)
            with self.assertRaises(ValueError):
                audit._evidence(dict(review, raw=raw[:3]), h)
            with self.assertRaises(AssertionError):
                audit._evidence(dict(review, raw=raw*2.), h)

    def test_shortlist_matches_only_original_commands(self):
        record = _fixture()
        with patch.object(audit.fast, '_check_plan'):
            audit._check_review(record, deepcopy(record))
            bad = deepcopy(record)
            bad['coupled']['queues'][0][0][2] += .004
            with self.assertRaises(AssertionError):
                audit._check_review(bad, record)
            bad = deepcopy(record)
            bad['review']['bias_mm'][1][0] += .1
            with self.assertRaises(AssertionError):
                audit._check_review(bad, record)
            bad = deepcopy(record)
            bad['review']['raw'][0][0][0][0][0] += .002
            with self.assertRaises(ValueError):
                audit._check_review(record, bad)

    def test_use_same_action_for_each_forecast(self):
        record = _fixture()
        states = np.tile(STATE, (2, 1, 1))
        states[1, 1, 0] += .012
        z = dict(ticks=[0, 1], state=states, observed=states)
        sensor = dict(neighbor_peak_mm=15.)
        with patch.object(audit.fast, '_stroke'):
            audit._stroke(sensor, record, z, 0)
        result = audit._reviews([sensor['review']])
        self.assertEqual(result['changed_push'], 1)
        self.assertEqual(result['solver']['ticks'], 3600)
        for key, drift, peak in [('fast', -7., 10.), ('raw', 1., 2.), ('corrected', -2., 5.)]:
            f = result['forecasts'][key]
            self.assertAlmostEqual(f['drift_bias_mm'], drift)
            self.assertAlmostEqual(f['drift_mae_mm'], abs(drift))
            self.assertAlmostEqual(f['drift_rmse_mm'], abs(drift))
            self.assertAlmostEqual(f['peak_mae_mm'], peak)
            self.assertAlmostEqual(f['neighbor_xy_mae_mm'], abs(drift)/2.)
        record['commands'] = record['coupled']['queues'][0]
        with patch.object(audit.fast, '_stroke'), self.assertRaises(AssertionError):
            audit._stroke({}, record, z, 0)

    def test_rerank_receives_actual_previous_choice_and_past_impulses(self):
        previous_plan = _fixture()
        record = _fixture(1)
        proposal = record['review']['proposal']
        controller = Mock()
        history = [(STATE, np.zeros(5), STATE, .04), (STATE, np.zeros(5), STATE, .05)]
        with patch.object(fidelity_lab, 'planner', controller, create=True), patch.object(
                audit.fast, '_from_paths', return_value=proposal) as build, patch.object(audit.fast, '_seeds') as seeds:
            inputs = (STATE, GOAL, 1, None, LAYOUT, 'full', history)
            audit._decision(record, inputs, previous_plan)
        self.assertIs(build.call_args.args[-1], previous_plan['commands'])
        self.assertIs(seeds.call_args.args[-1], previous_plan)
        args = controller.rerank.call_args.args
        self.assertIs(args[0], proposal)
        self.assertIs(args[3], history)
        self.assertIs(args[6], previous_plan)
        np.testing.assert_array_equal(args[7], record['review']['raw'])
        controller.plan.assert_not_called()

    def test_search_deadline_and_maximum_exclude_probe_and_stop(self):
        def row(split, times):
            sensors = [{}]+[dict(planning_ms=t, coupled=dict(horizon=h)) for t, h in zip(times, (2, 1))]
            return dict(source_split=split, planning_ms=[690., *times, 2.], sensors=sensors)
        rows = [row(s, t) for s in ('low', 'high') for t in ([301.], [200., 5.], [50., 202.])]
        with patch.object(audit.fast.v28, '_mode_summary', return_value={}):
            score = audit._mode_summary(rows)
        self.assertEqual(score['search_timing']['fraction_200_ms'], .6)
        self.assertEqual(score['search_timing']['max_ms'], 301.)
        self.assertEqual(score['first_search_timing']['decisions'], 4)
        self.assertEqual(score['warm_search_timing']['max_ms'], 202.)
        self.assertEqual(score['by_horizon']['1']['max_ms'], 202.)

    def test_separate_cohorts_pool_timing_and_check_every_checkpoint(self):
        self._pool(MODES, followup=False)

    def test_followup_scores_only_full_against_wide(self):
        self._pool(MORE, followup=True)

    def test_refit_scores_only_full_against_refit(self):
        self.assertEqual(audit._protocol('refit'), (FINAL, REFIT, refit_robot))
        self._pool(FINAL, followup='refit')

    def _pool(self, modes, followup):
        cohorts = {}
        for split, ms in [('low', 20.), ('high', 40.)]:
            rows = []
            for i in range(6):
                trials = {m: dict(final_mm=80., distance_mm=[80.], status='planner stop',
                                  source_split=split, planner_calls=1, planning_ms=[ms], sensors=[], strokes=0,
                                  changed_vs_initial=0, total_turn_deg=0., final_angle_deg=0.,
                                  peak_mm=0., max_endpoint_mm=0., screen=[],
                                  **audit.base._updates([], np.zeros((3, 2)))) for m in modes}
                commands = {m: np.empty((0, 5)) for m in modes}
                pairs = {f'{a}_vs_{b}': audit.base._pair(a, b, trials, commands)
                         for a, b in audit.combinations(modes, 2)}
                rows.append(dict(case=i, paired=pairs, **trials))
            vision = dict(valid=18, total=18, mean_xyz_mm=.1, max_xyz_mm=.2,
                          mean_angle_deg=.15, max_angle_deg=.25)
            group = audit._summarize(split, 'model', 'scan', {}, rows, vision, modes=modes)
            group.update(v22_sha256='baseline', v23_sha256='archive', v29_sha256='joint', v32_sha256='push')
            cohorts[split] = group
        merged = audit.combine(cohorts, followup=followup)
        self.assertEqual(merged['full']['timing']['median_ms'], 30.)
        self.assertIsNone(merged['full']['postprobe_timing']['median_ms'])
        self.assertEqual(merged[modes[0]]['stopped'], 12)
        self.assertEqual(set(merged['paired']), set(pairs))
        for other in (False, True, 'refit'):
            if other != followup:
                with self.assertRaises(ValueError):
                    audit.combine(cohorts, followup=other)
        json.dumps(merged, allow_nan=False)
        for key in ('model_sha256', 'v22_sha256', 'v23_sha256', 'v29_sha256', 'v32_sha256'):
            invalid = dict(cohorts, high=dict(cohorts['high'], **{key: 'wrong'}))
            with self.assertRaises(ValueError):
                audit.combine(invalid, followup=followup)


if __name__ == '__main__':
    unittest.main()
