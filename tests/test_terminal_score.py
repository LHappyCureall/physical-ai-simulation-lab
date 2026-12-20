"""Synthetic V56 trace and pairing tests. No Isaac Sim or model files required."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from terminal_lab import robot, score, score_replay, score_report, score_terminal as late


def trial(passed, success, *, breach=False, executed=True, possible=True, short=False):
    state = dict(executed=executed, passed=passed, breach=breach,
                 best_queue_mm=10. if possible else None, selected_queue_mm=11. if possible else None,
                 short_over_10=short)
    return dict(after={'4': state}, success=success, peak_mm=21. if breach else 20.,
                strokes=[{}]*(5 if executed else 3))


def decision(remaining, mode):
    joint = remaining == 2 and mode != 'noback'
    f = dict(raw_peaks_mm=[[6., 18.], [12., 19.]], body=0, event_p=[.1, .2, .7],
             onset_cost_m=0. if mode == 'noonset' else .004*(.7+.38*.2))
    h = dict(learning=dict(joint=joint), h=2 if joint else 1, cap=remaining, finalists=[f])
    if remaining <= 2 and mode != 'noback':
        h.update(predecessors=9 if joint else 0, expanded_parents=1 if joint else 0)
        f.update(backward_mm=.04 if joint else 0.)
    return h


class TerminalScore(unittest.TestCase):
    def test_protocol_and_replay_scope(self):
        roster = robot.independence()
        self.assertEqual((roster['v55'], roster['v55_gate'], roster['v56']), (32, 8, 116))
        self.assertEqual(sum(roster.values()), 840)
        groups = list(score_replay.jobs(Path('.')))
        self.assertEqual([len(m)*len(list(x)) for _, _, _, m, x in groups], [108, 108, 20, 20])
        qualify = list(score_replay.jobs(Path('.'), 'qualify', 'high', 0, 'full'))
        self.assertEqual(qualify[0][3], ('full',))
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'), block='qualify', split='high', case=2, publish=True)
        with self.assertRaises(ValueError):
            list(score_replay.jobs(Path('.'), 'ablate', 'low', 4))
        with self.assertRaises(ValueError):
            list(score_replay.jobs(Path('.'), 'paired', 'low', 0, 'uniform'))

    def test_check_canonical_scan_both_shapes_and_cohort(self):
        for split, ids, friction in [('low', [9, 54, 10], .173), ('high', [13, 2, 4], .493)]:
            shuffled = [x[::-1] for x in robot.arm_layout(split)]
            info = score._scene(shuffled, 'paired', split)
            self.assertEqual(info['catalog'], ids)
            self.assertEqual(info['target_friction'], friction)
            self.assertEqual(info['hausdorff_mm'], [0.]*3)
            with self.assertRaises(ValueError):
                score._scene(shuffled, 'qualify', split)
        with self.assertRaises(ValueError):
            score._scene(robot.arm_layout('low'), 'paired', 'high')

    def test_block_manifest_must_be_complete(self):
        with patch.object(score.common, 'read', return_value=dict(recordings=['full-000'])):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                score.evaluate('.', 'paired', 'low')

    def test_risk_uses_only_executed_prefix_and_highest_lane(self):
        for m in robot.BLOCKS['ablate'][2]:
            for n in (1, 2, 3, 4):
                score._options(decision(n, m), m, n)
        h = decision(2, 'full')
        h['finalists'][0]['raw_peaks_mm'][1][0] = 18.
        with self.assertRaisesRegex(ValueError, 'onset'):
            score._options(h, 'full', 2)
        h = decision(2, 'noonset')
        h['finalists'][0]['onset_cost_m'] = .001
        with self.assertRaises(ValueError):
            score._options(h, 'noonset', 2)
        with self.assertRaises(ValueError):
            score._options(h, 'v46', 2)

    def test_tree_disables_backward_search_and_checks_expansion(self):
        h = decision(2, 'full')
        with self.assertRaisesRegex(ValueError, 'joint'):
            score._options(h, 'noback', 2)
        h['expanded_parents'] = 0
        with self.assertRaisesRegex(ValueError, 'tree'):
            score._options(h, 'full', 2)
        h = decision(1, 'full')
        h['predecessors'] = 1
        with self.assertRaisesRegex(ValueError, 'tree'):
            score._options(h, 'full', 1)

    def test_carry_forward_and_irreversible_breach(self):
        held = trial(True, True, executed=False)
        failed = trial(False, False, executed=False)
        recovered = trial(False, True, short=True)
        lost = trial(True, False)
        out = late.summary([held, failed, recovered, lost])
        self.assertEqual(out['through_four'], 2)
        self.assertEqual(out['retained'], 1)
        self.assertEqual(out['fifth'], 2)
        self.assertEqual(out['pending'], 1)
        self.assertEqual(out['possible'], 1)
        self.assertEqual(out['selected'], 0)
        self.assertEqual(out['short_recovered'], 1)
        self.assertEqual(out['lost'], 1)
        with self.assertRaises(ValueError):
            late.terminal(trial(False, True, breach=True))

    def test_overlap_and_paired_effect_accounting(self):
        rows = [dict(a=trial(False, False, short=True), b=trial(False, True)),
                dict(a=trial(True, True), b=trial(False, True)),
                dict(a=trial(False, False, breach=True), b=trial(True, False))]
        result = late.comparison(rows, 'a', 'b', np.array([[0, 1, 2], [2, 1, 0]]))
        common = result['pending_both']
        self.assertEqual(common['layouts'], 1)
        self.assertEqual(common['a']['short'], 1)
        self.assertEqual(common['b']['recovered'], 1)
        delta = result['changes']
        self.assertEqual([delta[k]['count'] for k in ('through_four', 'recovered', 'lost')], [0, 2, 1])
        np.testing.assert_allclose(delta['recovered']['ci95'], [2/3, 2/3])

    def test_class_counts_and_empty_bootstrap_denominator(self):
        def search(n, pred):
            return dict(target_onsets=n, same_action=dict(event_count=n, event_p=np.eye(3)[pred]))
        rows = [dict(searches=[search(1, 1), search(3, 1)]),
                dict(searches=[search(4, 2), search(0, 0)])]
        info = dict(confusion=[[1, 0, 0], [0, 1, 0], [0, 1, 1]])
        result = late.onset(rows, info, np.array([[0, 0], [1, 1]]))
        self.assertEqual(result['majority_accuracy'], .5)
        single = result['classes']['one']
        self.assertEqual(single['recall'], 1.)
        self.assertEqual(single['precision'], .5)
        self.assertIsNone(single['recall_ci95'])
        self.assertIsNone(result['balanced_accuracy_ci95'])
        rows[0]['searches'][0]['target_onsets'] = 2
        with self.assertRaises(ValueError):
            late.onset(rows, info, np.array([[0, 1]]))

    def test_standard_library_recovers_fourth_from_pose_and_peak(self):
        row = trial(False, True)
        row.update(final_mm=9.)
        row['strokes'][3] = dict(miss_mm=10.01, cumulative_peak_mm=20.)
        self.assertTrue(score_report.labels(row)['recovered'])
        row['strokes'][3]['miss_mm'] = 10.
        with self.assertRaises(ValueError):
            score_report.labels(row)


if __name__ == '__main__':
    unittest.main()
