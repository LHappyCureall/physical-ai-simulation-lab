"""V32 multiple shooting, timing and trace validation. No Kit or Torch needed."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from shooting_lab import arm_score as audit
from shooting_lab.robot import MODES, SPLITS, arm_layout, robot
from coupled_lab import planner as beam
from adjoint_lab import robot as previous, planner as joint
from pose_lab.geometry import CELL


STATE, GOAL, _ = robot('dev')[0]
CELLS = arm_layout('dev')
PROBE = np.array([.36, .0, .45, .0, .4])
MODELS = (((None, None), None), None, dict(q90=12.))


def _posterior():
    return np.zeros((1, 3, 8)), np.ones(len(beam.GRID))/len(beam.GRID)


def _fixture(mode='full', h=2):
    state = STATE.copy()
    state[0, 0] += .025
    calls = [(STATE, PROBE, state, .1)]*(3-h)
    args = (state, GOAL, h, MODELS, CELLS, mode, calls, None)
    queues = np.broadcast_to(PROBE, (2, h, 5)).copy()
    queues[1, 0, 3] += .003
    endpoints = np.tile(state, (2, 5, h, 1, 1))
    endpoints[:, :, -1, 0, :2] = GOAL
    endpoints[0, 1:, :, 0, 0] -= .003
    endpoints[1, :, -1, 0, 0] -= .003
    radius = audit._radius(state, endpoints[:, :, 0], MODELS[2]['q90'])
    joint_m = beam._costs(endpoints, STATE, GOAL, CELLS)['joint_m']
    objective = joint_m+.00035*radius if mode == 'full' else joint_m
    opt = dict(warm_start=False, preconditioned=mode in ('pre', 'full'), calibrated=mode == 'full',
               iterations=4, continuity_mm=[2., 1.], radius_mm=radius.tolist(), initial_index=0,
               gain_mm=float(1000*(objective[0]-objective.min())))
    raw = dict(coupled=dict(queues=queues.tolist(), paths=endpoints.tolist()), shooting=opt)
    with patch.object(beam, 'update', return_value=_posterior()):
        plan = audit._from_paths(raw, *args)
    plan['planning_ms'] = 199.
    return json.loads(json.dumps(plan, allow_nan=False)), args


class ShootingArmTests(unittest.TestCase):
    def test_distinct_reset_seeds_and_shared_shapes(self):
        seen = set()
        for split, seed in zip(('dev', 'low', 'high'), (32061, 32062, 32063)):
            self.assertEqual(SPLITS[split][0], seed)
            radii = [np.linalg.norm(c, axis=1).max()+CELL/np.sqrt(2.) for c in arm_layout(split)]
            for (s, _, _), (other, _, _) in zip(robot(split), previous.robot(split)):
                self.assertFalse(np.array_equal(s, other))
                gap = np.linalg.norm(s[:, None, :2]-s[None, :, :2], axis=-1)-np.add.outer(radii, radii)
                self.assertGreater((gap+np.eye(3)).min(), .01)
                seen.add(s.tobytes())
        self.assertEqual(len(seen), 15)

    def test_full_reranks_calibrated_radii_and_preserves_raw_joint_score(self):
        for mode in ('cold', 'warm', 'pre', 'full'):
            for h in (1, 2):
                plan, args = _fixture(mode, h)
                self.assertEqual(plan['evaluated'], 10*h)
                self.assertEqual(plan['coupled']['selected'], int(mode == 'full'))
                self.assertEqual(int(np.argmin(plan['coupled']['joint_m'])), 0)
                audit._check_plan(plan, plan)
                bad = deepcopy(plan)
                bad['coupled']['objective_m'][0] += .1
                with self.assertRaises((ValueError, AssertionError)):
                    audit._check_plan(bad, plan)

    def test_no_warm_start_without_saved_continuation(self):
        plan, args = _fixture('warm', 1)
        plan['shooting']['warm_start'] = True
        with patch.object(beam, 'update', return_value=_posterior()):
            with self.assertRaises(ValueError):
                audit._from_paths(plan, *args)
            replay = audit._from_paths(plan, *args[:-1], [PROBE.tolist()]*2)
            audit._check_plan(plan, replay)

    def test_radius_uses_first_transition_and_stored_quantile(self):
        first = np.tile(STATE, (1, 5, 1, 1))
        first[:, :, 0, 0] += .05
        first[:, 1:, 0, 0] += .003
        first[:, 3, 1, 0] += .01
        np.testing.assert_allclose(audit._radius(STATE, first, 2.), [2.*np.sqrt(9.+6.+9.+4.)])
        plan, args = _fixture('cold')
        plan['shooting']['radius_mm'][0] += 1.
        with patch.object(beam, 'update', return_value=_posterior()), self.assertRaises(AssertionError):
            audit._from_paths(plan, *args)

    def test_malformed_bounds_and_numeric_replay(self):
        plan, args = _fixture()
        for component, value in enumerate([.29, -.2, .36, -.032, .33]):
            bad = deepcopy(plan)
            bad['coupled']['queues'][0][0][component] = value
            with patch.object(beam, 'update', return_value=_posterior()), self.assertRaises(ValueError):
                audit._from_paths(bad, *args)
        copy = deepcopy(plan)
        copy['shooting']['continuity_mm'][1] += .001
        audit._compare_full(plan, copy)
        copy['shooting']['radius_mm'][1] += 1.
        with self.assertRaises(AssertionError):
            audit._compare_full(plan, copy)
        copy['shooting']['iterations'] += 1
        with self.assertRaises(ValueError):
            audit._compare_full(plan, copy)

    def test_known_joint_beam_can_be_audited_without_cuda(self):
        _, args = _fixture()
        with patch.object(beam, 'update', return_value=_posterior()), patch.object(
                beam, '_predict', side_effect=lambda x, *unused: x.copy()):
            plan = joint.plan(*args[:5], 'cpu', args[6])
            plan['planning_ms'] = 600.
            plan['coupled']['objective_m'] = plan['coupled']['joint_m']
            rebuilt = audit._from_paths(plan, *args[:5], 'joint', *args[6:])
        audit._check_plan(plan, rebuilt)

    def test_first_shot_seeds_and_initial_argmin(self):
        raw = np.zeros((2, 16, 4))
        raw[:, :, 3] = .4
        module = SimpleNamespace(N=16, STEPS=4, seeds=lambda *unused: raw)
        x, y = STATE[0, :2]
        queues = np.tile([x-.086, y, x, y, .4], (32, 2, 1))
        opt = dict(iterations=4, initial_index=15, warm_start=False, continuity_mm=[2., 1.])
        plan = dict(coupled=dict(queues=queues, objective_m=np.arange(32)[::-1]), shooting=opt)
        with patch.dict('sys.modules', {'shooting_lab.shoot': module}):
            audit._seeds(plan, STATE, GOAL, None)
            opt['initial_index'] = 31
            with self.assertRaises(ValueError):
                audit._seeds(plan, STATE, GOAL, None)
            opt['initial_index'] = 15
            queues[3, 0, 1] += .002
            with self.assertRaises(AssertionError):
                audit._seeds(plan, STATE, GOAL, None)

    def test_replay_admits_only_past_measurements_and_never_needs_cuda(self):
        record, args = _fixture()
        finish = STATE.copy()
        finish[0, :2] = GOAL
        probe = dict(commands=[PROBE.tolist()])
        ticks = np.arange(3)
        with patch.object(audit.base, 'estimate', side_effect=[STATE, args[0], finish]), patch.object(
                beam.guard, 'plan', return_value=probe), patch.object(
                beam, 'update', return_value=_posterior()) as posterior, patch.object(audit, '_seeds') as check:
            seen, logs, actions, status = audit._replay(
                ticks, ticks, None, None, GOAL, 'full', MODELS, CELLS, [.1, .3],
                plans=[probe, record, dict(commands=[])], gpu=False)
        check.assert_called_once()
        self.assertEqual([len(c.args[0]) for c in posterior.call_args_list], [1, 2])
        self.assertEqual([c.args[0][-1][-1] for c in posterior.call_args_list], [.1, .3])
        self.assertEqual(status, 'planner stop')
        self.assertEqual((len(seen), len(logs), len(actions)), (3, 3, 2))
        audit._check_plan(record, logs[1])

    def test_deadline_and_calibration_exclude_probes_and_stops(self):
        def row(split, times):
            sensors = [{}]
            for h, t in zip((2, 1), times):
                sensors.append(dict(planning_ms=t, coupled=dict(horizon=h), sigma_mm=2.,
                                    predicted_target_xy_mm=3. if h == 1 else 0.,
                                    shooting=dict(radius_mm=2., warm_start=h == 1, changed_vs_joint=True,
                                                  changed_push_vs_joint=False, gain_mm=.4, continuity_mm=[2., 1.])))
            return dict(source_split=split, planning_ms=[10000., *times, .01], sensors=sensors)

        rows = [row(split, times) for split in ('low', 'high') for times in ([400.], [200., 1.], [50., 201.])]
        with patch.object(audit.v28, '_mode_summary', return_value={}):
            m = audit._mode_summary(rows)
        self.assertEqual(m['search_timing']['fraction_200_ms'], .6)
        self.assertEqual(m['first_search_timing']['decisions'], 4)
        self.assertEqual(m['warm_search_timing']['decisions'], 6)
        self.assertEqual(m['by_horizon']['1']['decisions'], 4)
        self.assertEqual(m['calibration_by_horizon']['1']['observed_rms_mm'], 3.)
        self.assertEqual(m['shooting']['coverage'], .6)
        self.assertEqual(m['shooting']['warm_starts'], 4)
        self.assertEqual(m['shooting']['continuity_searches'], 6)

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
            group.update(v22_sha256='baseline', v23_sha256='archive', v29_sha256='joint')
            cohorts[split] = group
        merged = audit.combine(cohorts)
        self.assertEqual(merged['full']['timing']['median_ms'], 30.)
        self.assertIsNone(merged['full']['postprobe_timing']['median_ms'])
        self.assertEqual(merged['joint']['stopped'], 12)
        self.assertEqual(len(merged['paired']), 10)
        json.dumps(merged, allow_nan=False)
        for key in ('model_sha256', 'v22_sha256', 'v23_sha256', 'v29_sha256'):
            invalid = dict(cohorts, high=dict(cohorts['high'], **{key: 'wrong'}))
            with self.assertRaises(ValueError):
                audit.combine(invalid)


if __name__ == '__main__':
    unittest.main()
