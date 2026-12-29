"""V132 paired measurements, frame timing and offline result invariants."""
from copy import deepcopy
import unittest

import numpy as np

from focus_lab import planner, robot, score, score_protocol as protocol, score_report, score_trace, view
from pose_lab.audit import read
from unified_lab.arm_score import _scan


def packet():
    """One artificial shared prefix plus a later state available to only one arm."""
    z = dict(ticks=np.array([0, 3, 4]), actions=np.ones((2, 5)))
    for key in ('state', 'q', 'tcp', 'paddle', 'contact', 'phase', 'command_id',
                'rgb', 'depth', 'burst_rgb', 'burst_depth'):
        z[key] = np.arange(5)
    return z


class TestScoreContract(unittest.TestCase):
    def test_prefix_includes_last_state_but_excludes_next_impulse(self):
        z = packet()
        h = score_trace.fingerprint(z)
        for key, index in (('state', 4), ('actions', 1), ('paddle', 3), ('rgb', 2)):
            z[key][index] += 1
            self.assertEqual(h, score_trace.fingerprint(z))
        for key, index in (('state', 3), ('actions', 0), ('paddle', 2), ('burst_rgb', 1)):
            z[key][index] += 1
            self.assertNotEqual(h, score_trace.fingerprint(z))
            z[key][index] -= 1

    def test_zero_and_missing_magnitudes(self):
        self.assertEqual(protocol.stats([None, 0., 0.])['p95'], 0.)
        self.assertAlmostEqual(protocol.stats([None, 0., 1.])['p95'], .95)
        self.assertIsNone(protocol.stats([])['mean'])
        with self.assertRaises(ValueError):
            protocol.stats([np.nan])

    def test_design_and_no_unpaired_controls(self):
        for block, n, arms in (('gate', 12, 2), ('paired', 108, 2), ('ablate', 12, 7)):
            families, modes, generate = protocol.verify_schedule(robot, block)
            self.assertEqual(sum(len(generate(s)) for s in families), n)
            self.assertEqual(len(modes), arms)
        with self.assertRaisesRegex(ValueError, 'layout'):
            protocol.verify_cases(dict(layouts=108, cases=[]), 'paired')

    def test_remove_only_incremental_fee(self):
        reviews = [dict(update=dict(parent_fee_m=.002, update_m=-.002)),
                   dict(update=dict(parent_fee_m=-.004, update_m=.002)), dict(update=None)]
        prices = [dict(total_m=.002, blocked=False), dict(total_m=.004, blocked=False),
                  dict(total_m=-1., blocked=True)]
        s = dict(review=reviews, descent128=dict(rows=prices))
        self.assertEqual(protocol.without_update(s), 1)
        prices[0]['blocked'] = prices[1]['blocked'] = True
        self.assertIsNone(protocol.without_update(s))

    def test_forecast_matches_dispatched_mode(self):
        record = dict(case=5, split='low')
        step = dict(radius_reference_deg=20., tail_reference_prob=.1, radius_deg=24., tail_prob=.2)
        windows = [dict(record, windows=[dict(push=2, steps=[step])])]
        for mode in ('v128', 'notail', 'full', 'noservo'):
            parent = mode in ('v128', 'notail')
            warning = dict(radius_deg=20. if parent else 24., tail_prob=.1 if parent else .2)
            arm = dict(searches=[dict(stroke=1, queue_length=1, angular=warning)])
            study = dict(cases=[dict(record, **{mode:arm})])
            self.assertEqual(protocol.compare_live(study, mode, windows), 1)
            warning['tail_prob'] += .01
            with self.assertRaises(ValueError):
                protocol.compare_live(study, mode, windows)


class TestArchivedProbe(unittest.TestCase):
    """Use an old recorded withdrawal as a fixture, supplying duplicate top frames."""
    @classmethod
    def setUpClass(cls):
        src = robot.v128.ROOT/'paired/low'
        meta = read(src/'manifest.json')
        scan = cls.scan = _scan(src/'scan.npz', meta['scan_sha256'])
        z, log = score_trace.load(src/'full-021', ('low', 21, 'full'))
        z.update(restored=z['state'][z['ticks'][1]].copy(), burst_rgb=z['rgb'][[1, 1]],
                 burst_depth=z['depth'][[1, 1]], aux_ticks=np.array([], dtype=int),
                 aux_rgb=[], aux_depth=[], aux_K=view.K2, aux_T=view.T2)
        log.update(shared_probe=True, mode='v128')
        row, transverse = score_trace.measure(z, log['plans'])
        row.update(score_trace.sensing(z, log, scan, planner.select_servo))
        row.update(searches=[score.decision(z, k, p, scan[2], transverse, row['strokes'])
                             for k, p in enumerate(log['plans']) if k and 'horizon' in p],
                   actions=z['actions'].tolist(), status=log['status'],
                   planning_ms=[p['planning_ms'] for p in log['plans']])
        cls.row, cls.z, cls.log = row, z, log

    def test_score_preserves_baseline_readings(self):
        protocol.validate_trial(self.row, 'v128')
        values = score_report.fields(self.row)
        self.assertEqual(values['probe_frames_used'], 1)
        self.assertEqual(values['probe_target_correction_mm'], 0.)
        self.assertEqual(values['retreats'], 1)
        self.assertEqual(score_report.coverage([self.row])['aux_views'], 0)

    def test_missing_side_view_and_restore_mismatch(self):
        row = deepcopy(self.row)
        row['servo'][0]['requested'] = True
        with self.assertRaisesRegex(ValueError, 'camera'):
            protocol.validate_trial(row, 'v128')
        row = deepcopy(self.row)
        row['probe']['restore_max_abs'] = .0001
        with self.assertRaisesRegex(ValueError, 'restored'):
            protocol.validate_trial(row, 'v128')

    def test_one_physical_probe_for_two_arms(self):
        copies = [dict(v128=self.row, full=deepcopy(self.row))]
        v = protocol.focus(copies, protocol.BASELINE)
        s = v['shared_probe']
        self.assertEqual(s['physical_pushes'], 2*len(self.row['strokes'])-1)
        self.assertEqual(s['physical_ticks'], 2*self.row['physics_ticks']-self.row['probe']['ticks'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            protocol.focus(copies*2, protocol.BASELINE)
        copies[0]['full']['probe']['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'Different'):
            protocol.focus(copies, protocol.BASELINE)

    def test_servo_cadence_and_requested_rate(self):
        log = deepcopy(self.log)
        log['plans'][1]['requested_hz'] += 1.
        with self.assertRaisesRegex(ValueError, 'frequency'):
            score_trace.feedback(self.z, log, planner.select_servo, self.z['servo_pose'], [], self.z['observed'])

    def test_incomplete_burst_and_wrong_protocol(self):
        z = dict(self.z, burst_rgb=self.z['burst_rgb'][:1])
        with self.assertRaisesRegex(ValueError, 'images'):
            score_trace.reconstruct(z, 'full', self.scan)
        row = deepcopy(self.row)
        row['probe']['extra'] = 2
        with self.assertRaisesRegex(ValueError, 'consensus'):
            protocol.validate_trial(row, 'v128')

    def test_inherited_servo_is_unchanged_on_v128(self):
        self.assertTrue(self.row['servo'])
        self.assertEqual(protocol.fine_effect([self.row])['frames'], 0)
        values = score_trace.inherited_shift(np.array([0., 0., 0., 1.]),
                                             np.array([-.003, .001]), np.array([-.002, .002]))
        self.assertAlmostEqual(values['fine_along_mm'], -1.)
        self.assertAlmostEqual(values['fine_left_mm'], 1.)

    def test_policy_control_keeps_parent(self):
        row = deepcopy(self.row)
        row['probe']['extra'] = 2
        for kind in ('preflight', 'servo'):
            last = -100
            for f in row[kind]:
                if f['primary']<3 and (kind=='preflight' or f['tick']-last>=16):
                    f['requested'] = True
                    last = f['tick']
        for s in row['searches']:
            for q in s['review']:
                if q['feasible'] and s['stroke'] in (1, 2):
                    q['update'] = dict(parent_fee_m=q['learn_m'], update_m=0.)
        protocol.validate_trial(row, 'nolearn')
        eligible = next(q for s in row['searches'] for q in s['review'] if q['update'])
        eligible['update']['update_m'] += .0001
        with self.assertRaisesRegex(ValueError, 'fee'):
            protocol.validate_trial(row, 'nolearn')
