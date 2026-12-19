"""Audit invariants for paired V35–V36 RGB-D planning and executed trajectories."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from fidelity_lab.robot import FOLLOWUP, REFIT, SPLITS as OLD
from reach_lab import arm_score as score
from reach_lab.robot import CONFIRM, MODES, SPLITS, protocol, robot


def decision(h=2):
    state = robot('dev')[0][0]
    queues = np.tile([.37, .02, .44, .02, .41], (3, h, 1))
    queues[1, 0, 3] += .028
    queues[2, 0, 2:4] = [.37, -.04]
    poses = np.tile(state, (3, 5, h, 1, 1))
    poses[0, :, :, 0, 0] += .035
    poses[1, :, :, 0, 0] += .048
    examined = (10+2*8 if h == 2 else 12)+3*5*h
    trace = dict(selected=1, queues=queues.tolist(), paths=poses.tolist(), objective_m=[.05, .01, .10],
                 q=[-.4, .5, -.1], risk=[.003, .04, .7], route=['direct', 'detour' if h == 2 else 'direct', 'direct'],
                 primitive=['forward', 'oblique', 'side'], first_choices=10, side_options=2,
                 continuations=8 if h == 2 else 0, screened=8 if h == 2 else 12, nominal_hits=1,
                 solver=dict(ticks=60*examined, blocks=100, diagonal=10, newton=110, pcg=200,
                             fallback=0, unconverged=0, peak_residual=1.e-6))
    return dict(commands=trace['queues'][1], predicted=trace['paths'][1][0], evaluated=examined,
                cost_m=.01, sigma_mm=0., reach=trace)


class TestReachArm(unittest.TestCase):
    def test_layout_families_have_distinct_seeds(self):
        seeds = [m[0] for group in (SPLITS, CONFIRM, OLD, FOLLOWUP, REFIT) for m in group.values()]
        self.assertEqual(len(seeds), len(set(seeds)))
        for key in ('low', 'high'):
            self.assertEqual(SPLITS[key][1:], OLD[key][1:])
            self.assertEqual(CONFIRM[key][1:], OLD[key][1:])
        self.assertEqual(MODES, ('v34', 'reach', 'value', 'full'))
        self.assertEqual(protocol(True)[0], ('v34', 'full'))

    def test_reach_replay_checks_all_actions_and_cumulative_solves(self):
        for h in (1, 2):
            source = decision(h)
            score._check_plan(dict(source, planning_ms=100.), source)
            for field, value in [('selected', 2), ('risk', [-.1, .5, .8]), ('q', [.9, .5, .1]),
                                 ('primitive', ['forward']*3), ('route', ['other']*3), ('side_options', 22)]:
                bad = deepcopy(source)
                bad['reach'][field] = value
                with self.assertRaises((ValueError, AssertionError), msg=field):
                    score._check_plan(dict(bad, planning_ms=5.), source)
            bad = deepcopy(source)
            # A trace counting only the five material finalists omits the geometry search.
            bad['reach']['solver']['ticks'] = 60*5*h*3
            bad['evaluated'] = 5*h*3
            with self.assertRaises(ValueError):
                score._validate(bad)
            bad = deepcopy(source)
            bad['reach']['paths'][0][2][0][1][0] += .005
            with self.assertRaises(AssertionError):
                score._check_plan(dict(bad, planning_ms=5.), source)

    def test_recorded_clock_and_stop_reason_checked(self):
        stop = dict(commands=[], reason='within goal tolerance')
        score._check_plan(dict(stop, planning_ms=4.), stop)
        for invalid in (None, True, 0., -1., np.nan):
            with self.assertRaises(ValueError):
                score._check_plan(dict(stop, planning_ms=invalid), stop)
        with self.assertRaises(ValueError):
            score._check_plan(dict(stop, planning_ms=1., reason='unreachable'), stop)

    def test_inclusive_budget_and_postprobe_timing(self):
        rows = [dict(sensors=[{}, dict(planning_ms=200., reach={'horizon': 1})],
                     planning_ms=[275., 200., 5.], strokes=2, final_mm=6., peak_mm=20.1),
                dict(sensors=[{}, dict(planning_ms=201., reach={'horizon': 2})],
                     planning_ms=[500., 201.], strokes=2, final_mm=9., peak_mm=18.)]
        with patch.object(score.v26, '_mode_summary', return_value=dict(mpc={})), patch.object(
                score, '_reach_summary', return_value={}):
            summary = score._mode_summary(rows)
        self.assertEqual(summary['search_timing']['within_200_ms'], 1)
        self.assertEqual(summary['search_timing']['max_ms'], 201.)
        self.assertEqual(summary['postprobe_timing']['decisions'], 3)
        self.assertEqual(summary['timing']['decisions'], 5)
        self.assertEqual(summary['within_10_mm_and_peak'], 1)

    def test_risk_uses_measured_next_endpoint_and_not_peak(self):
        tr = decision()['reach']
        r = dict(horizon=2, remaining=2, candidates=3, feasible=0, chosen_hit=False, risk=.3,
                 primitive='side', measured_primitive='oblique', route='detour', solver=tr['solver'],
                 target_xy_mm=2., neighbor_xy_mm=4., drift_error_mm=-1., peak_error_mm=-5.)
        rows = [dict(neighbor_endpoint_mm=20., neighbor_peak_mm=24., reach=r),
                dict(neighbor_endpoint_mm=21., neighbor_peak_mm=25., reach=dict(r, drift_error_mm=3.))]
        out = score._reach_summary(rows)
        self.assertAlmostEqual(out['risk_brier'], (.3**2+.7**2)/2.)
        self.assertEqual(out['next_breaches'], 1)
        self.assertEqual(out['drift_mae_mm'], 2.)
        self.assertEqual(out['drift_bias_mm'], 1.)
        self.assertEqual(out['routes'], {'detour': 2})
        self.assertEqual(out['measured_primitive'], {'oblique': 2})

    def test_trials_with_stops_stay_in_joint_denominator(self):
        for confirm in (False, True):
            modes, splits, _ = protocol(confirm)
            groups = {}
            for split, t in [('low', 30.), ('high', 50.)]:
                rows = []
                for i in range(splits[split][1]):
                    trials = {}
                    for mode in modes:
                        trials[mode] = dict(
                            final_mm=10. if mode == 'full' else 10.1, distance_mm=[10.1], status='planner stop',
                            source_split=split, planner_calls=1, planning_ms=[t], sensors=[], strokes=0,
                            changed_vs_initial=0, total_turn_deg=0., final_angle_deg=0., peak_mm=21.,
                            max_endpoint_mm=20. if i % 2 else 20.1, **score.base._updates([], np.zeros((3, 2))))
                    queues = {m: np.empty((0, 5)) for m in modes}
                    pairs = {f'{a}_vs_{b}': score.base._pair(a, b, trials, queues)
                             for a, b in score.combinations(modes, 2)}
                    rows.append(dict(case=i, paired=pairs, **trials))
                vision = dict(valid=18, total=18, mean_xyz_mm=.1, max_xyz_mm=.2,
                              mean_angle_deg=.1, max_angle_deg=.2)
                group = score._summarize(split, 'model', 'scan', {}, rows, vision, modes=modes)
                group.update(confirm=confirm, v22_sha256='22', v23_sha256='23', v29_sha256='29',
                             v32_sha256='32', v33_sha256='33', residual_sha256='res')
                groups[split] = group
            merged = score.combine(groups, confirm)
            self.assertEqual(merged['full']['timing']['median_ms'], 40.)
            self.assertIsNone(merged['full']['search_timing']['median_ms'])
            self.assertEqual(merged['full']['stopped'], 12)
            self.assertEqual(merged['full']['within_10_mm_and_limit'], 6)
            self.assertEqual(merged['full']['within_10_mm_and_peak'], 0)
            self.assertEqual(merged['paired']['v34_vs_full']['successes_gained'], 6)
            json.dumps(merged, allow_nan=False)
            with self.assertRaises(ValueError):
                score.combine(groups, not confirm)
            for field in ('model_sha256', 'residual_sha256', 'v33_sha256'):
                bad = dict(groups, low=dict(groups['low'], **{field: 'changed'}))
                with self.assertRaises(ValueError):
                    score.combine(bad, confirm)


if __name__ == '__main__':
    unittest.main()
