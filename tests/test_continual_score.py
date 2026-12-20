"""CPU-only V52 audit regression tests. All actions and sensor arrays are synthetic."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from continual_lab import response, robot, score, score_events as events, score_replay
from continual_lab import score_report as report
from refine_lab.score_metrics import outcome, timing


def candidate(cost, delta=(.001, -.002, .08), allowed=True):
    base = np.zeros((3, 7))
    base[:, 6] = 1.
    roll = Rotation.from_euler('x', .12)
    base[0, 3:] = roll.as_quat()
    after = base.copy()
    after[0, :2] += delta[:2]
    after[0, 3:] = (Rotation.from_euler('z', delta[2])*roll).as_quat()
    return dict(base_cost_m=cost, base_pose=base.tolist(), body=0, feasible=allowed,
                path=[after.tolist()], commands=[[.31, .01, .35, .02, .4]],
                event_p=[.2, .3, .5], correction=list(delta))


class TestContinualScore(unittest.TestCase):
    def test_block_schedule_and_replay_jobs(self):
        self.assertEqual(robot.independence()['v52'], 116)
        jobs = list(score_replay._jobs(Path('.')))
        self.assertEqual([len(modes)*len(list(roster)) for _, _, _, modes, roster in jobs],
                         [108, 108, 16, 16])
        chosen = list(score_replay._jobs(Path('.'), 'paired', 'high', 53, 'v46'))
        self.assertEqual(chosen[0][3], ('v46',))
        for args in [('paired', 'low', 54, None), ('ablate', 'high', 0, 'v46'),
                     ('ablate', 'low', None, None), (None, 'low', 0, None)]:
            with self.assertRaises(ValueError):
                list(score_replay._jobs(Path('.'), *args))
        with self.assertRaises(ValueError):
            score_replay.replay('.', block='paired', split='low', case=1, publish=True)

    def test_incomplete_manifest_and_overlap(self):
        with patch.object(response, 'load', return_value={'full': {'prior': [1., 0., 0.]}}), \
                patch.object(score.common, 'read', return_value=dict(recordings=['full-000'])):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                score.evaluate('.', 'paired', 'low')
        with patch.object(score.common, '_key', return_value=0), self.assertRaisesRegex(ValueError, 'repeated'):
            robot.independence()

    def test_contact_edges_at_boundary_and_simultaneous(self):
        impulses = np.zeros((6, 3, 3))
        impulses[:, 1, 2] = 1.  # neighbor-neighbor impulse never changes the class
        impulses[0, 0, 1] = 1.e-7
        self.assertEqual(events.contact_count(impulses), 0)
        impulses[:2, 0, 1:] = 1.
        impulses[3:, 0, 1] = 1.
        self.assertEqual(events.contact_count(impulses), 3)
        self.assertEqual(response.events(impulses), 2)
        self.assertEqual(events.contact_count(impulses[1:2]), 2)
        self.assertEqual(events.contact_count(impulses[-2:]), 1)
        impulses[-1, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            events.contact_count(impulses)

    def test_changing_rank_need_not_change_contact(self):
        f = [candidate(-1., allowed=False), candidate(.01), candidate(.02)]
        h = dict(finalists=f, selected=2, learning=dict(mode='full', before=1, changed=False, reranked=True))
        events.intervention(h, 'full', None)
        f[2]['commands'][0][0] += .01
        with self.assertRaises(ValueError):
            events.intervention(h, 'full', None)
        h['learning']['changed'] = True
        events.intervention(h, 'full', None)
        h['learning']['before'] = 0
        with self.assertRaises(ValueError):
            events.intervention(h, 'full', None)
        with self.assertRaises(ValueError):
            events.intervention(h, 'v46', None)
        h.update(finalists=[], selected=None,
                 learning=dict(mode='noreplay', before=None, changed=False, reranked=False))
        events.intervention(h, 'noreplay', None)

    def test_branch_checks_and_ablation_isolation(self):
        f = candidate(0.)
        events._finalist(f, 'noevent', [.2, .3, .5])
        with self.assertRaises(AssertionError):
            events._finalist(f, 'noevent', [.1, .3, .6])
        with self.assertRaises(ValueError):
            events._finalist(f, 'norotation', None)
        f['path'][0][0][3:] = f['base_pose'][0][3:]
        with self.assertRaises(ValueError):
            events._finalist(f, 'full', None)
        f = candidate(.01, (.001, -.001, 0.))
        events._finalist(f, 'norotation', None)
        f['body'] = 2
        with self.assertRaises(ValueError):
            events._finalist(f, 'full', None)
        f = candidate(.01, (0., 0., 0.))
        f.update(body=2, event_p=[0.]*3)
        events._finalist(f, 'full', None)
        f.update(body=0, event_p=[.3, .4, .4])
        with self.assertRaises(ValueError):
            events._finalist(f, 'full', None)

    def test_identical_action_and_quaternion_sign(self):
        f = candidate(.02)
        actual = np.array(f['path'][0])
        actual[:, 3:] *= -1.
        s = events.comparison(f, actual, events=3, hand=0.)
        self.assertAlmostEqual(s['base_mm'], np.sqrt(5.))
        self.assertAlmostEqual(s['base_deg'], np.degrees(.08))
        self.assertAlmostEqual(s['corrected_mm'], 0.)
        self.assertAlmostEqual(s['corrected_deg'], 0.)

    def test_same_action_uncertainty_resamples_layouts_and_keeps_misses(self):
        a = dict(base_mm=5., corrected_mm=1., base_deg=4., corrected_deg=6.,
                 event_count=0, event_p=[1., 0., 0.], paddle_target_Ns=1.e-7)
        b = dict(a, base_mm=1., event_count=1, event_p=[0., 0., 1.], paddle_target_Ns=.1)
        c = dict(b, event_count=4)
        rows = [dict(searches=[dict(same_action=a), dict(same_action=b)]),
                dict(searches=[{}, dict(same_action=c)])]
        result = events.same_action(rows, np.array([[0, 0], [1, 1]]))
        self.assertEqual(result['strokes'], 3)
        self.assertEqual(result['no_target_impulse'], 1)
        self.assertEqual(result['confusion'], [[1, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertAlmostEqual(result['accuracy'], 2/3)
        self.assertAlmostEqual(result['brier'], 2/3)
        self.assertAlmostEqual(result['mm']['improvement'], 4/3)
        self.assertAlmostEqual(result['deg']['improvement'], -2.)
        np.testing.assert_allclose(result['mm']['ci95'], [.05, 1.95])
        self.assertIsNone(result['by_event']['multiple']['mm']['ci95'])
        blank = events.same_action([dict(searches=[])], np.array([[0]]))
        self.assertIsNone(blank['accuracy'])
        self.assertEqual(blank['by_event']['none']['strokes'], 0)

    def test_flips_with_identical_totals_and_stops(self):
        left = dict(category='pass', actions=[[1], [2]], success=True)
        right = dict(category='other_stop', actions=[[1]], success=False, shortfall_mm=3.,
                     final_mm=14., peak_mm=7.)
        cases = [dict(split='low', case=0, a=left, b=right),
                 dict(split='high', case=0, a=right, b=left)]
        result = score._transitions(cases, 'a', 'b')
        self.assertEqual(result['matrix'], {'pass': {'other_stop': 1}, 'other_stop': {'pass': 1}})
        self.assertEqual(result['gained'][0]['split'], 'high')
        self.assertEqual(result['lost'][0]['first_different_stroke'], 2)
        self.assertIsNone(score._first_change([[1.]], [[1.+1.e-9]]))

    def test_all_tick_peak_and_strict_time_budget(self):
        state = np.zeros((3, 3, 13))
        state[:, :, 6] = 1.
        state[:, 0, 0] = [.080, .02, .01]
        state[1, 1, 0] = .020001
        z = dict(state=state, goal=np.zeros(2), ticks=np.array([0, 2]),
                 contact=np.zeros((2, 3, 3)))
        result = outcome(z)[0]
        self.assertTrue(result['endpoint_success'])
        self.assertFalse(result['success'])
        state[1, 1, 0] = .020
        self.assertTrue(outcome(z)[0]['success'])
        for successes, ms, ok in [(59, 120., False), (60, 119.999, True)]:
            row = dict(trials=108, successes=successes, search=timing([ms]))
            score.prior._deadline(row['search'], [ms])
            targets = score.prior._targets(row)
            self.assertEqual(targets['at_least_55_percent'], ok)
            self.assertEqual(targets['search_p95_under_120_ms'], ok)

    def test_standard_library_recount(self):
        self.assertAlmostEqual(report.p95([3., 1., 2.]), 2.9)
        self.assertEqual(report.p95([120.]), 120.)
        with self.assertRaises(ValueError):
            report.p95([1., float('inf')])
        counts, p = report.discordant([True]*6+[False], [False]*7)
        self.assertEqual(counts, dict(gained=0, lost=6, both=0, neither=1))
        self.assertEqual(p, .03125)
        self.assertEqual(report.discordant([True], [True])[1], 1.)
        result = events.comparison(candidate(.01), np.array(candidate(.01)['base_pose']), 2, .05)
        rows = [dict(searches=[dict(body=0, queue_length=1, same_action=result)])]
        info = events.same_action(rows, np.array([[0]]))
        report.predictions(rows, info)
        info['confusion'][2][2] = 0
        with self.assertRaises(ValueError):
            report.predictions(rows, info)


if __name__ == '__main__':
    unittest.main()
