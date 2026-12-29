"""The physical scoreboard must retain rejected approaches and discarded contacts."""
import unittest

import numpy as np

from descent_lab.score_protocol import (aggregate, alternatives, compare_live, validate_selection,
                                        validate_trial, verify_cases)
from descent_lab.score_replay import check
from descent_lab.score_trace import measure, phase_clock, physical


def trajectory(tail=0):
    """A synthetic target placed on the goal by the probe. It can move again during a withdrawal."""
    total = 6+tail
    state = np.zeros((total+1, 3, 13))
    state[:, :, 6] = 1.
    state[6:, 0, 0] = .05
    return dict(state=state, tcp=np.zeros((total+1, 3)), goal=np.array([.05, 0.]), ticks=np.array([0, 6]),
                command_id=np.r_[np.zeros(6, int), np.ones(tail, int)],
                phase=np.r_[np.arange(6), np.zeros(tail, int)],
                actions=np.array([[0., 0., .05, 0., .2]]),
                paddle=np.zeros((total, 3)), contact=np.zeros((total, 3, 3)))


def safety(gap, base, tip=0., learn=0.):
    angular = .0004
    edge = .0006*max(0., 4.-gap)
    tilt = min(.018, .029*tip)
    cost = angular+edge+tilt
    return dict(total_m=cost+base+learn, gap_mm=[gap, 10., 20.], tilt=[0., 0., 0.],
                prob=.1, spread_deg=10., radius=23., mass=[.25, .5, .25],
                tilt_prob=[[tip]*3]*3, tip_m=tilt, edge_m=edge, angular_m=angular,
                p15=tip, p45=tip, fee_m=cost, blocked=tip >= .35 or gap < 1.2,
                tip_block=tip >= .35, sweep_block=gap < 1.2)


def inspection(index, retreat, next_index=None):
    return dict(index=index, retreat=retreat, next=next_index if retreat else index,
                visible=[True, False, True], shift_mm=[0., 0., 0.], stale=False,
                gap_mm=[9., 3. if retreat else 4., 9.], limits_mm=[2., 4., 2.],
                offers=[] if next_index is None else
                [dict(index=next_index, gap_mm=[9., 5., 4.], cost_m=.0064)])


def search():
    rows = [safety(1.1, 0.), safety(5., .002), safety(5., .006), safety(6., 0., .35)]
    d = dict(rows=rows, selected=2, prior=0, proposed=1,
             checks=[inspection(1, True, 2), inspection(2, False)])
    s = dict(descent128=d, selected_index=2, queue_length=1, verified=4, allowed=4,
             review=[dict(first=[i*.01, 0.], feasible=True, cost_m=q['total_m'], learn_m=0.,
                          prior_m=q['total_m']-q['fee_m'])
                     for i, q in enumerate(rows)])
    s['alternatives'] = alternatives(s)
    return s


class DescentStudy(unittest.TestCase):
    def test_final_after_abort_and_instantaneous_breach(self):
        z = trajectory(3)
        # At the decision boundary the arm was within both tolerances.
        z['state'][7, 2, 1] = .020001
        z['state'][9, 0, 0] = .062
        plans = [dict(planning_ms=v) for v in (3., 81.)]
        row, _ = measure(z, plans)
        self.assertEqual(row['crossing'], dict(push=2, tick=7, phase='approach', body=2))
        self.assertEqual(row['strokes'][0]['peak_mm'], 0.)
        self.assertAlmostEqual(row['final_mm'], 12.)
        self.assertFalse(row['success'])
        self.assertEqual(row['abort_ticks'], 3)
        self.assertEqual(len(row['strokes']), 1)
        row.update(searches=[], planning_ms=[3., 81.], actions=z['actions'].tolist(),
                   preflight=[], status='planner stop', servo=[])
        validate_trial(row, 'full')
        m = aggregate([row])
        self.assertEqual(m['all_calls']['decisions'], 2)
        self.assertEqual(m['all_calls']['under_80_ms'], 1)
        self.assertEqual(m['descent']['aborted'], 1)
        row['peak_mm'] = 0.
        with self.assertRaises(ValueError):
            validate_trial(row, 'full')

    def test_aborted_approach_impulses_count_only_in_physical_record(self):
        u = np.array([0., 0., .05, 0., .4])
        probe = phase_clock(0, u, [])
        end = len(probe)
        checks = [dict(tick=end+200, retreat=True)]
        tail = phase_clock(end, None, checks)
        phase = np.r_[probe, tail]
        n = len(phase)
        state = np.zeros((n+1, 3, 13))
        state[..., 6] = 1.
        state[end:, 0, 0] = .05
        state[end+200, 1, 1] = .022
        q = np.zeros((n+1, 9))
        q[:, 0] = np.linspace(0., .2, n+1)
        hand = np.zeros((n, 3))
        hand[end-1, 0] = .3
        hand[end+199, 1] = .4
        z = dict(initial=state[0, :, :7], goal=np.array([.05, 0.]), phase=phase, actions=u[None],
                 observed=state[[0, end], :, :7], ticks=np.array([0, end]), state=state, q=q,
                 command_id=np.r_[np.zeros(end, int), np.ones(len(tail), int)], hz=240,
                 paddle=hand, contact=np.zeros((n, 3, 3)), tcp=np.zeros((n+1, 3)), K=np.eye(3), T=np.eye(4))
        log = dict(actions=[u.tolist()], status='planner stop', planner_ticks=[0, end], ticks=[0, end],
                   plans=[dict(commands=[u.tolist()], planning_ms=2.),
                          dict(commands=[], planning_ms=4., descent128=dict(checks=checks))],
                   paddle_Ns=[.3, .4, 0.], contact_Ns=np.zeros((3, 3)), hand_impulse_Ns=[.3])
        inputs = (z, log, (z['initial'], z['goal'], []), None, (z['K'], z['T'], []))
        physical(*inputs)
        row, _ = measure(z, log['plans'])
        self.assertFalse(row['success'])
        self.assertEqual(row['abort_ticks'], 428)
        self.assertEqual(row['crossing']['tick'], end+200)
        self.assertEqual(row['abort']['paddle_Ns'], .4)
        self.assertEqual(row['abort']['descent_ns'], .4)
        log['paddle_Ns'][1] = 0.
        with self.assertRaises(AssertionError):
            physical(*inputs)

    def test_breach_precedes_push_despite_recovery(self):
        z = trajectory()
        z['state'][2, 1, 0] = .021
        z['state'][2, 1, 3:7] = np.sqrt(.5)*np.array([1., 0., 0., 1.])
        row, _ = measure(z, [dict(planning_ms=5.)])
        self.assertFalse(row['success'])
        self.assertTrue(row['endpoint_success'])
        self.assertEqual(row['crossing']['phase'], 'descend')
        self.assertEqual(row['tip']['first']['tick'], 2)
        self.assertAlmostEqual(row['tip']['peak_deg'][1], 90.)

    def test_phase_clock_for_two_withdrawals(self):
        checks = [dict(tick=t, retreat=True) for t in (210, 638)]
        p = phase_clock(10, None, checks)
        self.assertEqual(len(p), 856)
        self.assertEqual(int((p == 1).sum()), 88)
        self.assertFalse((p == 2).any())
        checks[-1]['tick'] += 1
        with self.assertRaisesRegex(ValueError, 'observation'):
            phase_clock(10, None, checks)

    def test_replacement_is_checked_again(self):
        s = search()
        self.assertEqual(s['alternatives']['nosweep'], 0)
        self.assertEqual(s['alternatives']['notip'], 3)
        validate_selection(s, 'full')
        s['descent128']['checks'].pop()
        with self.assertRaisesRegex(ValueError, 'unchecked'):
            validate_selection(s, 'full')

    def test_blocked_or_uncalibrated_candidates(self):
        s = search()
        s['descent128']['rows'][3]['blocked'] = False
        with self.assertRaisesRegex(ValueError, 'rejection'):
            validate_selection(s, 'full')
        s = search()
        s['descent128']['rows'][1]['tilt_prob'][0] = [0., 1., 0.]
        with self.assertRaisesRegex(ValueError, 'ordinal'):
            validate_selection(s, 'full')

    def test_missing_pose_requires_larger_margin(self):
        s = search()
        s['descent128']['checks'][0]['limits_mm'][1] = 2.
        with self.assertRaisesRegex(ValueError, 'clearance'):
            validate_selection(s, 'full')

    def test_reference_uses_same_command(self):
        item = dict(stroke=1, queue_length=1, angular=dict(radius_deg=10., tail_prob=.2))
        record = dict(split='low', case=1)
        study = dict(cases=[dict(record, v124=dict(searches=[item]))])
        step = dict(radius_reference_deg=10., tail_reference_prob=.2, radius_deg=3., tail_prob=.01)
        cases = [dict(record, windows=[dict(push=2, steps=[step])])]
        self.assertEqual(compare_live(study, 'v124', cases), 1)
        item['angular']['radius_deg'] = 3.
        with self.assertRaises(ValueError):
            compare_live(study, 'v124', cases)

    def test_replay_checks_filtered_shortlist(self):
        check([None, dict(fee=.004)], [None, dict(fee=.004)], 'ranking')
        with self.assertRaises(ValueError):
            check([None, dict(fee=.004)], [dict(fee=.004), None], 'ranking')

    def test_incomplete_panel_rejected(self):
        with self.assertRaises(ValueError):
            verify_cases(dict(layouts=1, cases=[]), 'paired')
