"""Tests of impulse labels, split discipline and independent contact probabilities."""
from copy import deepcopy
import unittest

import numpy as np

from horizon_lab.score_metrics import measurements
from pose_lab.audit import read
from recovery_lab import impact


class ContactLabels(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((7,3,13))
        self.state[:,:,6] = 1.
        self.contact = np.zeros((6,3,3))
        self.ticks = np.array([0,2,4,6])

    def event(self):
        return impact.labels(self.contact,self.state,self.ticks)

    def test_half_open_interval_and_no_double_counting(self):
        self.contact[[1,4],0,2] = self.contact[[1,4],2,0] = .02
        self.assertFalse(self.event()['contact'])
        self.contact[2,2,1] = self.contact[2,1,2] = .001
        event = self.event()
        self.assertTrue(event['contact'])
        self.assertFalse(event['target_contact'])
        self.assertTrue(event['onset'])
        self.assertAlmostEqual(event['impulse_Ns'],.001)
        self.assertEqual(event['active_ticks'],1)

    def test_ongoing_contact_and_strict_cutoff(self):
        self.contact[1:3,0,2] = self.contact[1:3,2,0] = .007
        self.contact[3,0,1] = self.contact[3,1,0] = impact.PULSE
        event = self.event()
        self.assertTrue(event['contact'] and event['target_contact'])
        self.assertFalse(event['onset'] or event['breach'])
        self.assertEqual(event['active_ticks'],1)

    def test_drift_does_not_define_a_collision(self):
        self.state[4,2,0] = .020
        self.assertFalse(self.event()['breach'])
        self.state[4,2,0] = .021
        event = self.event()
        self.assertTrue(event['breach'] and event['first_breach'])
        self.assertFalse(event['contact'])
        self.state[2,1,1] = .025
        self.assertFalse(self.event()['first_breach'])

    def test_malformed_impulses(self):
        for i,j,value in [(0,0,.1),(1,2,-.01),(0,2,np.nan)]:
            self.contact.fill(0.)
            self.contact[:,i,j] = self.contact[:,j,i] = value
            with self.assertRaises(ValueError):
                self.event()
        self.contact.fill(0.)
        self.contact[3,2,1] = .002
        with self.assertRaises(ValueError):
            self.event()

    def test_historical_contact_and_drift_match_independent_measurement(self):
        r = impact.robot.v84
        stem = r.ROOT/'paired/low/full-000'
        sample = impact.trial(stem,'low',0,'full',r.protocol('paired')[2]('low')[0])
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            step = measurements(z)[1][1]
        self.assertEqual(sample['contact'],step['pair_contact'])
        self.assertEqual(sample['target_contact'],step['target_pair'])
        self.assertEqual(sample['onset'],step['contact_onsets']>0)
        self.assertAlmostEqual(sample['peak_mm'],step['peak_mm'])


class ContactScoring(unittest.TestCase):
    def test_brier_and_binary_table(self):
        rows = [dict(x=np.ones(len(impact.FIELDS)),contact=c,target_contact=c,
                     breach=d,first_breach=d,onset=c) for c in (True,False) for d in (True,False)]
        result = impact.summarize(rows,np.zeros(len(impact.FIELDS)),.25)
        for tag in ('both','contact_only','breach_only','neither'):
            self.assertEqual(result[tag],1)
        self.assertEqual(result['true_positive'],2)
        self.assertEqual(result['false_positive'],2)
        self.assertAlmostEqual(result['brier'],.25)
        self.assertAlmostEqual(result['constant_brier'],.3125)
        other = deepcopy(rows)
        for r in other:
            r['breach'] = not r['breach']
        np.testing.assert_array_equal(impact.fit(other)[0],impact.fit(rows)[0])

    def test_predecessors_and_holdout_are_separate(self):
        self.assertNotIn(impact.robot,impact.TRAIN)
        self.assertNotIn(impact.robot.v84,impact.TRAIN)
        self.assertEqual(len(impact.TRAIN),6)
        report = read(impact.REPORT)
        self.assertEqual(report['holdout'],'V84')
        self.assertEqual(report['training'],[c.ROOT.name for c in impact.TRAIN])
        self.assertEqual(report['checkpoint'],impact.digest(impact.WEIGHTS))
        self.assertEqual(report['threshold'],.5)
        self.assertEqual(report['impulse_threshold_Ns'],1.e-7)
        self.assertEqual(report['fields'],list(impact.FIELDS))
