"""V30 trajectory search, timing and trace validation. No Kit or Torch needed."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from adjoint_lab import arm_score as audit, planner
from adjoint_lab.robot import MODES, SPLITS, arm_layout, robot
from coupled_lab import planner as beam, robot as previous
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



MODELS = (((None, None), None), None, {})


def _posterior():
    return np.zeros((1, 3, 8)), np.ones(len(beam.GRID))/len(beam.GRID)


def _fixture(h=2):
    pose = STATE.copy()
    pose[0, 0] += .045
    history = [(STATE, PROBE, pose, .1)]*(3-h)
    args = (pose, GOAL, h, MODELS, CELLS, 'cpu', history)
    with patch.object(beam, 'update', return_value=_posterior()), patch.object(
            beam, '_predict', side_effect=_mock_push):
        raw = planner.plan(*args)
    raw['planning_ms'] = 12.
    return json.loads(json.dumps(raw, allow_nan=False)), args


class AdjointArmTests(unittest.TestCase):
    def test_distinct_reset_seeds_and_shared_shapes(self):
        seen = set()
        for split, seed in zip(('dev', 'low', 'high'), (30061, 30062, 30063)):
            self.assertEqual(SPLITS[split][0], seed)
            radii = [np.linalg.norm(c, axis=1).max()+CELL/np.sqrt(2.) for c in arm_layout(split)]
            for (s, _, _), (other, _, _) in zip(robot(split), previous.robot(split)):
                self.assertFalse(np.array_equal(s, other))
                gap = np.linalg.norm(s[:, None, :2]-s[None, :, :2], axis=-1)-np.add.outer(radii, radii)
                self.assertGreater((gap+np.eye(3)).min(), .01)
                seen.add(s.tobytes())
        self.assertEqual(len(seen), 15)


    def test_reconstruct_cpu_queues_and_reject_inconsistent_paths(self):
        for horizon in (1, 2):
            record, args = _fixture(horizon)
            with patch.object(beam, 'update', return_value=_posterior()):
                rebuilt = audit._from_paths(record, *args)
            self.assertEqual(len(rebuilt['commands']), horizon)
            audit.v28._check_plan(record, rebuilt)
            audit._compare_full(record, rebuilt)
            bad = deepcopy(record)
            bad['coupled']['paths'][0][0][0][1][0] += .01
            with self.assertRaises((ValueError, AssertionError)), patch.object(
                    beam, 'update', return_value=_posterior()):
                audit.v28._check_plan(bad, audit._from_paths(bad, *args))

    def test_check_gradient_steps_and_gain_without_cuda(self):
        record, args = _fixture()
        trace = record['coupled']
        queues = np.asarray(trace['queues'])
        paths = np.asarray(trace['paths'])

        class Runner:
            predict = staticmethod(_mock_push)

            @staticmethod
            def gradient(queue, *unused):
                return np.broadcast_to([0., 1., -.5, -.2, 0.], queue.shape)

        z, posterior = _posterior()
        points = beam._points(z, posterior)
        (actions, forecasts, _), opt = planner._optimize(
            Runner(), args[0], GOAL, STATE, CELLS, points, None, (queues, paths, 0))
        self.assertGreater(len(opt['steps']), 0)
        costs = beam._costs(forecasts, STATE, GOAL, CELLS)['joint_m']
        winner = int(costs.argmin())
        opt.update(accepted=winner >= len(queues), gain_m=float(costs[opt['incumbent']]-costs[winner]))
        self.assertEqual(audit._optimization(opt, actions, costs, winner, planner.refine), len(queues))
        adj = dict(coupled=dict(queues=actions.tolist(), paths=forecasts.tolist()), optimization=opt)
        with patch.object(beam, 'update', return_value=_posterior()):
            reconstructed = audit._from_paths(adj, *args[:5], 'adjoint', args[-1])
        self.assertEqual(reconstructed['coupled']['selected'], winner)
        self.assertEqual(reconstructed['evaluated'], record['evaluated']+10*len(opt['steps']))
        for change in [dict(accepted=not opt['accepted']), dict(gain_m=-1.),
                       dict(gradient=np.zeros_like(opt['gradient'])), dict(incumbent=-1)]:
            with self.assertRaises((ValueError, AssertionError)):
                audit._optimization(dict(opt, **change), actions, costs, winner, planner.refine)

    def test_replay_gpu_logs_uses_only_past_measurements_and_no_cuda(self):
        record, args = _fixture()
        final = STATE.copy()
        final[0, :2] = GOAL
        probe = dict(commands=[PROBE.tolist()])
        ticks = np.arange(3)
        with patch.object(audit.base, 'estimate', side_effect=[STATE, args[0], final]), patch.object(
                beam.guard, 'plan', return_value=probe) as common, patch.object(
                beam, 'update', return_value=_posterior()) as posterior, patch.object(
                planner, '_runner', side_effect=AssertionError('GPU required unexpectedly')):
            seen, logs, actions, status = audit._replay(
                ticks, ticks, None, None, GOAL, 'gpu', MODELS, CELLS, [.1, .3],
                plans=[probe, record, dict(commands=[])], gpu=False)
        self.assertEqual(common.call_args.args[5:], ('risk', []))
        self.assertEqual([len(c.args[0]) for c in posterior.call_args_list], [1, 2])
        self.assertEqual([c.args[0][-1][-1] for c in posterior.call_args_list], [.1, .3])
        self.assertEqual(status, 'planner stop')
        self.assertEqual((len(seen), len(logs), len(actions)), (3, 3, 2))
        audit.v28._check_plan(record, logs[1])

    def test_replay_allows_quaternion_sign_but_rejects_action_and_metric_changes(self):
        record, _ = _fixture()
        same = deepcopy(record)
        p = same['coupled']['paths'][0][0][0][0]
        p[3:] = [-v for v in p[3:]]
        audit._compare_full(record, same)
        p[0] += .001
        with self.assertRaises(ValueError):
            audit._compare_full(record, same)
        with self.assertRaises(ValueError):
            audit._compare_full(record, dict(record, commands=[]))

    def test_timing_is_first_per_cohort_and_horizon(self):
        rows = [dict(source_split=s, planning_ms=t, sensors=[]) for s in ('low', 'high')
                for t in ([.5, 10.], [.4, 1., 20.], [.4, 3., 2.])]
        with patch.object(audit.v28, '_mode_summary', return_value={}):
            metrics = audit._mode_summary(rows)
        self.assertEqual(metrics['first_postprobe_timing']['median_ms'], 15.)
        self.assertEqual(metrics['warm_postprobe_timing']['median_ms'], 2.)
        self.assertEqual(metrics['first_postprobe_timing']['decisions'], 4)
        self.assertEqual(metrics['warm_postprobe_timing']['decisions'], 6)
        self.assertEqual(metrics['by_horizon']['1']['decisions'], 4)
        self.assertIsNone(metrics['optimization']['gain_mm'])

    def test_separate_cohorts_pool_timing_and_check_every_checkpoint(self):
        cohorts = {}
        for split, ms in [('low', 20.), ('high', 40.)]:
            rows = []
            for i in range(6):
                trials = {m: dict(final_mm=80., distance_mm=[80.], status='planner stop',
                                  source_split=split, planner_calls=1, planning_ms=[ms], sensors=[], strokes=0,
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
        self.assertEqual(merged['adjoint']['timing']['median_ms'], 30.)
        self.assertIsNone(merged['adjoint']['postprobe_timing']['median_ms'])
        self.assertEqual(merged['cpu']['stopped'], 12)
        self.assertEqual(len(merged['paired']), 6)
        json.dumps(merged, allow_nan=False)
        for key in ('model_sha256', 'v22_sha256', 'v23_sha256'):
            invalid = dict(cohorts, high=dict(cohorts['high'], **{key: 'wrong'}))
            with self.assertRaises(ValueError):
                audit.combine(invalid)


if __name__ == '__main__':
    unittest.main()
