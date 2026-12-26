"""V84 roster, intervention and measurement checks. No simulator is required."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cycle_lab import score_rollout as cycle
from bound_lab import backward, robot, score, score_replay, score_report, score_rollout
from bound_lab.score_protocol import (CONTROLS, DESIGN, FAMILIES, INTERVENTIONS, approach, capacity,
                                      changes, roster, sensitivity, verify_cases, verify_schedule, winners,
                                      handoffs, spin_effect)
from pose_lab.geometry import CELL
from reach_lab import contact
from refine_lab.score_metrics import indices


def proposal(mode='full'):
    path = np.zeros((1, 3, 7))
    path[..., 6] = 1.
    row = dict(stage_cost_m=.002, lanes=5, unrotated=path.tolist(), yaw_delta=[0.], path=path.tolist(),
               fork_cost_m=0., world_cost_m=.0012, cost_m=.010, budget_cost_m=0., reach_cost_m=.0008,
               policy_cost_delta_m=0., commands=[[.4, .01, .42, .01, .35]], drive_cost_m=.003,
               guard_cost_m=.002, residual_mm=1., capacity_mm=20., clearance_mm=8.)
    h = dict(budget_level='normal', backward=True, staging_rays=4, move_rays=2, generated=0,
             screened=5, kept=4, unsafe_removed=5, drive_rays=3, finalists=[row], tested_children=0,
             fork=False, rotation=True, gpu=True, learning=dict(mode=mode))
    return h, row


def bid(cost, x=.4, body=0, feasible=True):
    return dict(first=[x, .01, .5, .01, .35], body=body, feasible=feasible,
                costs=dict.fromkeys(INTERVENTIONS, cost))


def reviewed():
    pool = [bid(-1., feasible=False), bid(0.), bid(.3), bid(.4, x=.41, body=2)]
    pool[2]['costs']['noworld'] = -.1
    pool[3]['costs']['noreach'] = -.2
    return dict(review=pool, deployed='full', selected_index=1, issued=pool[1]['first'],
                verified=4, allowed=3, queue_length=1, selected_body=0, stroke=3, drive_rays=4,
                unsafe_removed=1, drive_reviewed=True, drive_feasible=True, drive_selected=False)


class TestBoundScore(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(sum(robot.independence().values()), 1926)
        self.assertEqual([len(roster(k)) for k in DESIGN], [108, 12])
        self.assertEqual(verify_schedule(robot, 'ablate')[1], CONTROLS)
        for i, s in enumerate(FAMILIES):
            observed = [x[::-1] for x in robot.arm_layout(s)]
            stats = score.scene(observed, 'paired', s)
            self.assertEqual(stats['footprint_ids'][0], 95+i)
            self.assertEqual(stats['hausdorff_mm'], [0., 0., 0.])
            with self.assertRaises(ValueError):
                score.scene(observed, 'paired', FAMILIES[i-1])

    def test_resets_are_disjoint(self):
        for block in robot.BLOCKS:
            _, groups, source = robot.protocol(block)
            for s in groups:
                tiles = robot.arm_layout(s, block)
                for i, (pose, _, _) in enumerate(source(s)):
                    axes = Rotation.from_quat(pose[:, 3:]).as_matrix()[:, :2, :2]
                    xy = [c@r.T+p[:2] for c, r, p in zip(tiles, axes, pose)]
                    for a, b in combinations(range(3), 2):
                        basis = np.hstack([axes[a], axes[b]])
                        distance = np.abs((xy[a][:, None]-xy[b][None])@basis)
                        width = sum(np.abs(axes[j].T@basis).sum(0) for j in (a, b))*CELL/2
                        self.assertTrue((distance >= width).any(axis=2).all(), (block, s, i, a, b))

    def test_replay_coverage(self):
        jobs = list(score_replay.jobs(Path('.')))
        sizes = [(b, s, len(m)*len(list(rows))) for _, b, s, m, rows in jobs]
        self.assertEqual(sizes, [(b, s, n) for b, n in [('paired', 54), ('ablate', 15)] for s in FAMILIES])
        self.assertEqual(sum(n for _, _, n in sizes), 276)
        for args in [('qualify','east',0), ('qualify','high',6), ('ablate','west',3),
                     ('paired','low',0,'noreach'), ('ablate','west',2,'fixedbudget')]:
            with self.assertRaises(ValueError):
                list(score_replay.jobs(Path('.'), *args))
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'), block='ablate', split='east', case=1, publish=True)

    def test_paired_roster_and_resampling(self):
        def fake(src, block, s):
            return dict(cases=[dict(block=block, split=s, case=i) for i in range(DESIGN[block][1])])
        with patch.object(score, 'evaluate', side_effect=fake), patch.object(
                score, 'study', side_effect=lambda c, m: dict(layouts=len(c))):
            for block in DESIGN:
                record = score.evaluate_both(Path('.'), block)
                families, n, _ = DESIGN[block]
                self.assertEqual(tuple(record['cohorts']), families)
                rows = record['cases']
                groups = np.array([r['split'] for r in rows])[indices(rows)]
                for s in families:
                    self.assertTrue(np.all((groups == s).sum(axis=1) == n))
                rows[-1] = rows[0]
                with self.assertRaises(ValueError):
                    verify_cases(record, block)

    def test_baseline_rejects_interventions(self):
        score.validate(dict(finalists=[]), 1, 'v46')
        for key in score.FIELDS:
            with self.assertRaises(ValueError):
                score.validate(dict(finalists=[{key:0}]), 1, 'v46')
        for key in score.COUNTS:
            with self.assertRaises(ValueError):
                score.validate(dict(finalists=[], **{key:0}), 1, 'v46')

    def test_raw_denominator_and_fee_projection(self):
        h, f = proposal()
        saved = deepcopy(h)
        mapped, mode = score.project([{}, {}, dict(horizon=h)], 'full')
        head = mapped[2]['horizon']
        self.assertEqual(h, saved)
        self.assertEqual(head['screened'], 10)
        self.assertEqual(mode, 'full')
        self.assertAlmostEqual(head['finalists'][0]['cost_m'], .010-.002-.0012-.003-.002)
        for change in (dict(kept=6), dict(drive_rays=5), dict(unsafe_removed=0),
                       dict(unsafe_removed=5.), dict(drive_rays=-1)):
            with self.assertRaises(ValueError):
                score.validate(dict(h, **change), 2, 'full')
        for key, value in (('drive_cost_m',.031), ('capacity_mm',-1.), ('clearance_mm',np.nan),
                           ('residual_mm',-.1), ('guard_cost_m',.026)):
            with self.assertRaises(ValueError):
                score.validate(dict(h, finalists=[dict(f, **{key:value})]), 2, 'full')

    def test_noreach_preserves_v83_probability(self):
        h, row = proposal('noreach')
        h['drive_rays'] = 0
        with self.assertRaises(ValueError):
            score.validate(h, 2, 'noreach')
        row.update(capacity_mm=0., drive_cost_m=0.)
        mapped, mode = score.project([{}, {}, dict(horizon=h)], 'noreach')
        self.assertEqual(mode, 'full')
        self.assertEqual(mapped[2]['horizon']['finalists'][0]['reach_cost_m'], .0008)
        self.assertEqual(h['learning']['mode'], 'noreach')

    def test_norisk_removes_both_interventions(self):
        h, f = proposal('norisk')
        h.update(screened=10, unsafe_removed=0)
        with self.assertRaises(ValueError):
            score.validate(h, 2, 'norisk')
        f['guard_cost_m'] = 0.
        score.validate(h, 2, 'norisk')
        h['unsafe_removed'] = 1
        with self.assertRaises(ValueError):
            score.validate(h, 2, 'norisk')

    def test_fixed_pool_honors_veto_and_tie_order(self):
        self.assertEqual(winners([bid(3.),bid(-10.,feasible=False),bid(3.)])['full'], 0)
        self.assertIsNone(winners([bid(0.,feasible=False)])['full'])
        s = reviewed()
        c = changes(s)
        self.assertEqual(c['noworld'], dict(queue=True, command=False, body=False))
        self.assertEqual(c['noreach'], dict(queue=True, command=True, body=True))
        with self.assertRaises(ValueError):
            changes(dict(s, selected_index=2))
        with self.assertRaises(ValueError):
            changes(dict(s, issued=[0.]*5))
        s['review'][2]['costs']['norisk'] = float('nan')
        with self.assertRaises(ValueError):
            changes(s)

    def test_replacing_spin_differs_from_removing_all_pose_updates(self):
        s = reviewed()
        s['review'][3]['costs']['v78'] = -.5
        effect = changes(s)
        self.assertTrue(effect['v78']['command'])
        self.assertFalse(effect['noworld']['command'])
        del s['review'][0]['costs']['v78']
        with self.assertRaises(ValueError):
            changes(s)

    def test_empty_search_and_multiple_actions(self):
        s = reviewed()
        empty = dict(s, selected_index=None, issued=None, review=[], queue_length=0,
                     verified=0, allowed=0, stroke=4)
        rows = [dict(searches=[s,dict(s,stroke=1)]), dict(searches=[empty])]
        values = sensitivity(rows)
        self.assertEqual((values['searches'], values['selected'], values['layouts']), (3, 2, 1))
        self.assertEqual(values['changed']['noreach'], dict(queues=2, commands=2, bodies=2, layouts=1))
        self.assertEqual(sensitivity(rows,5)['selected'], 0)

    def test_clearance_uses_all_three_rotated_footprints(self):
        pose, _, _ = robot.protocol('paired')[2]('east')[0]
        frame = contact.frame(pose[:, :7], robot.arm_layout('east'))
        starts = np.r_[pose[:, :2], [[.42,.06],[.55,-.08]]]
        np.testing.assert_allclose([score.clearance(frame, p) for p in starts],
                                   1000.*backward.margins(frame, starts), atol=1.e-8)

    def test_measured_contact_is_distinct_from_geometry(self):
        def event(gap, hit):
            return dict(gap_mm=gap, descent=hit, descent_ns=2. if hit else 0., neighbor=hit)
        info = approach([dict(post_probe=[event(6.,True), event(-.5,False)])])
        self.assertEqual(info['clear']['contacts'], 1)
        self.assertEqual(info['below']['contacts'], 0)
        self.assertEqual(info['min_gap_mm'], -.5)

    def test_capacity_denominators_and_missing_frame(self):
        def sample(a, b, success, lost=False):
            s = dict(stroke=3, queue_length=1, deployed='full', adjustments=dict(residual_mm=a),
                     observed_residual_mm=b)
            return dict(after={'4':dict(executed=True, breach=lost, passed=False)},
                        searches=[s], success=success)
        info = capacity([sample(10., None, True), sample(12.,9.,False), sample(4.,14.,False,True)])
        self.assertEqual((info['executed'], info['measured'], info['mae_mm']), (3,2,6.5))
        self.assertEqual((info['false_open'], info['false_blocked']), (1,1))
        self.assertEqual(info['within'], dict(pending=1, recovered=1))
        self.assertEqual(info['beyond'], dict(pending=1, recovered=0))

    def test_intervention_does_not_change_candidate_order_or_veto(self):
        row = dict(commands=[[0.]*5], body=0, unrotated=[], path=[], world_cost_m=0., yaw_delta=[])
        for key, value in [('body',2), ('commands',[[.5]*5]), ('feasible',False), ('world_cost_m',.01)]:
            with self.assertRaises(ValueError):
                score.confirm([dict(row,feasible=True)], [dict({**row,'feasible':True},**{key:value})],
                              'noworld', 'full')

    def test_matched_reference_keeps_identical_sequences(self):
        from bound_lab import world
        with patch.object(cycle, 'analyze') as run:
            score_rollout.analyze(Path('.'), 'paired', 'full', {}, {}, {})
        self.assertIs(run.call_args.kwargs['correction'], world.apply)
        self.assertIs(run.call_args.kwargs['reference'], score_rollout.reference)
        case = {'windows':[dict(steps=[dict(yaw_after_deg=2., rotation_after_deg=3., xy_after_mm=4.,
                    yaw_reference_deg=1., rotation_reference_deg=2., xy_reference_mm=4., level_deg=0.)])]}
        summary = cycle.summary([case], np.array([[0]]), 1, baseline='reference')
        self.assertEqual(summary['rotation_deg']['improvement'], -1.)
        self.assertEqual(summary['xy_mm']['improvement'], 0.)

    def test_fold_continuations_before_comparing_heading(self):
        s = reviewed()
        s['review'][2]['costs']['v78'] = -.02
        effect = spin_effect([dict(searches=[s])])
        self.assertEqual(effect['changed'], 0)
        self.assertAlmostEqual(effect['median_margin_mm'], 400.)
        self.assertAlmostEqual(effect['median_nonzero_shift_mm'], 20.)
        s['review'][3]['costs']['v78'] = -.03
        effect = spin_effect([dict(searches=[s])])
        self.assertEqual(effect['changed'], 1)
        self.assertAlmostEqual(effect['max_shift_mm'], 410.)

    def test_pending_handoffs_distinguish_forecast_and_recovery(self):
        def row(residue, best, moved=True, passed=False):
            after = dict(executed=True, breach=False, passed=False, best_queue_mm=best)
            search = dict(stroke=3, queue_length=1, deployed='full', adjustments=dict(residual_mm=residue),
                          v77_residual_mm=7.)
            return dict(searches=[search], strokes=[None]*(5 if moved else 4), success=passed,
                        after={'4':after})
        values = handoffs([row(9., 10., passed=True), row(7., None, False),
                           row(8., 13.), row(12., 8.), row(10., 4.)])
        self.assertEqual(values['within'], dict(layouts=4, issued=3, forecast_hit=2, recovered=1))
        self.assertEqual(values['beyond']['forecast_hit'], 1)
        self.assertEqual(values['v77_within']['layouts'], 5)
        self.assertEqual(values['newly_rejected']['forecast_hit'], 1)
        self.assertEqual(values['newly_accepted']['layouts'], 0)
        with self.assertRaises(ValueError):
            handoffs([row(20., None, False, True)])
        with self.assertRaises(ValueError):
            handoffs([row(np.nan, None)])

    def test_archive_checks_every_reference_endpoint(self):
        step = dict(yaw_reference_deg=1., rotation_reference_deg=2., xy_reference_mm=3., xy_before_mm=5.)
        window = dict(steps=[step])
        forecasts = dict(reference={}, matching_prefix={}, cases=[dict(windows=[window])])
        with patch.object(score_report.cycle, 'check_rollout') as check:
            score_report.check_reference({}, forecasts)
        replay = check.call_args.args[2]['cases'][0]['windows'][0]['steps'][0]
        self.assertEqual(replay['xy_before_mm'], 3.)
        self.assertEqual(step['xy_before_mm'], 5.)
        del step['xy_reference_mm']
        with self.assertRaises(ValueError):
            score_report.check_reference({}, forecasts)

    def test_edge_term_uses_shortest_quaternion_arc(self):
        from bound_lab import planner
        raw = np.zeros((2,3,7))
        raw[...,6] = 1.
        raw[:,1:,0] = .10
        final = raw.copy()
        final[0,0,3:] = -Rotation.from_euler('z', .10).as_quat()
        item = dict(path=final, unrotated=raw)
        for version in (score, planner):
            self.assertAlmostEqual(version.world_fee(item, np.zeros(2)), .60*.08*np.sin(.05))
        final[0,0,3:] *= -1.
        self.assertAlmostEqual(score.world_fee(item, np.zeros(2)), .60*.08*np.sin(.05))
        final[1,0,3:] = Rotation.from_euler('z', 1.).as_quat()
        self.assertAlmostEqual(score.world_fee(item, np.zeros(2)), .009)


if __name__ == '__main__':
    unittest.main()
