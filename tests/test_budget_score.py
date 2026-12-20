"""V60 paired score tests on synthetic traces and deterministic scene schedules."""
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from budget_lab import robot, score, score_metrics as metrics, score_replay, score_report
from budget_lab.score_protocol import DESIGN, FAMILIES, roster, verify_cases
from pose_lab.geometry import CELL
from refine_lab.score_metrics import indices, timing
from terminal_lab.score_terminal import summary


def trial(through_three, through_four, passed, *, executed=5, short_four=False, short=False):
    fourth = dict(executed=executed >= 4, passed=through_four, breach=False, short_over_10=short_four,
                  best_queue_mm=8., selected_queue_mm=10.)
    strokes = [dict(miss_mm=14., cumulative_peak_mm=15.) for _ in range(executed)]
    if executed >= 3:
        strokes[2]['miss_mm'] = 10. if through_three else 14.
    if executed >= 4:
        strokes[3]['miss_mm'] = 10. if through_four else 14.
    return dict(after={'3': dict(passed=through_three, breach=False), '4': fourth},
                shortfall_mm=12. if short else 10., longitudinal_mm=-12. if short else -10.,
                success=passed, final_mm=10. if passed else 14., peak_mm=15., strokes=strokes, searches=[])


def decision(mode):
    f = dict(value=.31, logit=-1., budget_cost_m=0., policy_cost_delta_m=0., onset_cost_m=.001,
             underpush_cost_m=.002, pose_cost_m=-.001, base_cost_m=.014, cost_m=.016)
    return dict(compact=mode != 'nospeed', finalists=[dict(f, feasible=False), dict(f, feasible=True)],
                learning=dict(joint=True, behavior_p=[0., 1.], prior_pick=1), selected=1,
                h=2, cap=2, predecessors=9, expanded_parents=2)


class TestBudgetScore(unittest.TestCase):
    def test_new_targets_and_registry(self):
        self.assertEqual(sum(robot.independence().values()), 988)
        self.assertEqual(len(roster('paired')), 108)
        self.assertEqual(len(roster('ablate')), 8)
        for i, s in enumerate(FAMILIES):
            layout = robot.arm_layout(s)
            observed = [x[::-1] for x in layout]
            result = score.scene(observed, 'paired', s)
            self.assertEqual(result['footprint_ids'][0], 71+i)
            self.assertEqual(result['hausdorff_mm'], [0., 0., 0.])
            with self.assertRaises(ValueError):
                score.scene(observed, 'paired', FAMILIES[i-1])

    def test_each_reset_starts_with_disjoint_tiles(self):
        # Separating axes for each oriented square. No bounding-circle assumption.
        for block in (*robot.ADAPT, *robot.QUALIFY, *robot.BLOCKS):
            _, splits, source = robot.protocol(block)
            for split in splits:
                layout = robot.arm_layout(split, block)
                for i, (pose, _, _) in enumerate(source(split)):
                    rot = Rotation.from_quat(pose[:, 3:]).as_matrix()[:, :2, :2]
                    xy = [c@r.T+p[:2] for c, r, p in zip(layout, rot, pose)]
                    for a, b in combinations(range(3), 2):
                        axes = np.hstack([rot[a], rot[b]])
                        distance = np.abs((xy[a][:, None, :]-xy[b][None, :, :])@axes)
                        extent = CELL/2*sum(np.abs(rot[j].T@axes).sum(axis=0) for j in (a, b))
                        self.assertTrue(np.all((distance >= extent).any(axis=2)), (block, split, i, a, b))

    def test_all_eight_test_folders_and_separate_gate(self):
        jobs = list(score_replay.jobs(Path('.')))
        sizes = [(b, f, len(m)*len(list(rows))) for _, b, f, m, rows in jobs]
        self.assertEqual(sizes, [(b, f, n) for b, n in [('paired', 54), ('ablate', 10)] for f in FAMILIES])
        self.assertEqual(sum(n for _, _, n in sizes), 256)
        with self.assertRaises(ValueError):
            list(score_replay.jobs(Path('.'), 'qualify', 'west', 1))
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'), block='qualify', split='high', case=2, publish=True)
        with self.assertRaises(ValueError):
            list(score_replay.jobs(Path('.'), 'ablate', 'east', 1, 'noreplay'))

    def test_missing_or_duplicated_scene_is_rejected(self):
        rows = [dict(block='paired', split=s, case=i) for s, i in roster('paired')]
        info = dict(layouts=108, cases=rows)
        verify_cases(info, 'paired')
        rows[-1] = rows[26]
        with self.assertRaises(ValueError):
            verify_cases(info, 'paired')
        with patch.object(score.common, 'read', return_value=dict(recordings=['v46-000'])):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                score.evaluate('.', 'paired', 'east')

    def test_bootstrap_keeps_four_balanced_cohorts(self):
        rows = [dict(split=s) for s, _ in roster('paired')]
        draws = indices(rows)
        self.assertEqual(draws.shape, (5000, 108))
        groups = np.array([r['split'] for r in rows])[draws]
        for family in FAMILIES:
            self.assertTrue(np.all((groups == family).sum(1) == 27))

    def test_qualification_and_independent_study_sizes(self):
        def fake(src, block, split):
            n = DESIGN[block][1]
            return dict(cases=[dict(block=block, split=split, case=i) for i in range(n)])
        with patch.object(score, 'evaluate', side_effect=fake), patch.object(
                score, 'study', side_effect=lambda c, m: dict(layouts=len(c))):
            for block, expected in [('paired', 108), ('ablate', 8), ('qualify', 8)]:
                info = score.evaluate_both(Path('.'), block)
                self.assertEqual(info['layouts'], expected)
                self.assertEqual(tuple(info['cohorts']), DESIGN[block][0])

    def test_behavior_log_must_be_deterministic(self):
        h = decision('full')
        score.options(h, 'full', 2)
        h['learning']['behavior_p'] = [.2, .8]
        with self.assertRaisesRegex(ValueError, 'winner'):
            score.options(h, 'full', 2)
        h['learning'].update(prior_pick=None, behavior_p=[0., 0.])
        h['selected'] = None
        h['finalists'][1]['feasible'] = False
        score.options(h, 'full', 2)
        h['learning']['prior_pick'] = 0
        with self.assertRaisesRegex(ValueError, 'preliminary'):
            score.options(h, 'full', 2)
        with self.assertRaises(ValueError):
            score.options(h, 'v46', 2)

    def test_disabled_costs_checked_on_rejected_candidates(self):
        for mode, field in [('nobudget', 'budget_cost_m'), ('nopolicy', 'policy_cost_delta_m')]:
            h = decision(mode)
            f = h['finalists'][0]
            f[field], f['cost_m'] = .001, .017
            with self.assertRaisesRegex(ValueError, 'Ablated'):
                score.options(h, mode, 2)
        with self.assertRaisesRegex(ValueError, 'speed'):
            score.options(decision('full'), 'nospeed', 2)
        h = decision('noadapt')
        h['finalists'][1]['cost_m'] = .015
        with self.assertRaisesRegex(ValueError, 'decomposition'):
            score.options(h, 'noadapt', 2)

    def test_fourth_and_fifth_accounting_including_stops(self):
        rows = [trial(False, True, True), trial(True, False, True, short_four=True),
                trial(False, False, False, executed=4, short_four=True, short=True),
                trial(False, False, False, short=True)]
        totals = dict(terminal=summary(rows), short_over_10_mm=2)
        metrics.progress(totals, rows)
        q = totals['progress']
        self.assertEqual([q[k] for k in ('through_three', 'gained_four', 'lost_four')], [1, 1, 1])
        self.assertEqual(q['pending_and_short'], 2)
        self.assertEqual(q['short_received_fifth'], 1)
        self.assertEqual(q['short_recovered'], 1)
        self.assertEqual(q['still_short'], 1)
        self.assertEqual(q['new_short'], 1)
        self.assertEqual(q['short_final'], 2)
        totals.update(trials=4, successes=2, breaches=0, search={'decisions': 0, 'at_least_100_ms': 0},
                      work={'overall': {'proposed': 0}})
        score_report.recount(rows, totals)
        rows[0]['strokes'][2]['miss_mm'] = 9.
        with self.assertRaises(ValueError):
            score_report.recount(rows, totals)

    def test_paired_change_decomposition_and_common_underpush(self):
        cases = [dict(a=trial(False, False, False, short_four=True, short=True),
                      b=trial(False, False, True, short_four=True)),
                 dict(a=trial(True, True, True, executed=3), b=trial(False, True, True))]
        p = metrics.paired(cases, 'a', 'b', np.array([[0, 1], [1, 0]]))
        self.assertEqual([p[k]['difference'] for k in ('through_three', 'fourth_net', 'fifth_net')],
                         [-.5, .5, .5])
        subset = p['pending_and_short_both']
        self.assertEqual(subset['layouts'], 1)
        self.assertEqual(subset['a']['still_short'], 1)
        self.assertEqual(subset['b']['recovered'], 1)

    def test_primary_targets_and_search_work(self):
        for successes, ms, expected in [(70, 100., False), (71, 99.999, True)]:
            t = timing([ms])
            metrics.deadline(t, [ms])
            result = metrics.targets(dict(successes=successes, trials=108, search=t))
            self.assertEqual(result['at_least_65_percent'], expected)
            self.assertEqual(result['search_p95_under_100_ms'], expected)
        t = metrics._cost([dict(planning_ms=100., queue_length=0, proposed=23, verified=2,
                               solver=dict(ticks=1980))])
        self.assertEqual(t['executed'], 0)
        self.assertEqual(t['search']['at_least_100_ms'], 1)
        self.assertIsNone(metrics._cost([])['search']['p95_under_100_ms'])


if __name__ == '__main__':
    unittest.main()
