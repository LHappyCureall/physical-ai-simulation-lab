"""Check indexing, the strict displacement threshold and first-event censoring."""
import unittest

import numpy as np

from bound_lab.crossing import summarize, trace


class FirstEvent(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((7,3,13))
        self.state[2,1,0] = .020
        self.state[3,2,1] = .021
        self.state[4,2,1] = .030
        self.ticks = np.arange(0, 7, 2)
        self.phase = np.array([1,2,3,5,1,5])
        self.commands = np.repeat(np.arange(3), 2)
        f = dict(feasible=True, raw_peaks_mm=[[2.,16.],[8.,18.]])
        self.plans = [{},dict(horizon=dict(selected=0,finalists=[f],route='direct')),{}]

    def run_trace(self):
        return trace(self.state, self.ticks, self.phase, self.commands, self.plans)

    def test_first_sample_after_boundary(self):
        seen = self.run_trace()
        self.assertEqual(len(seen), 2)
        self.assertFalse(seen[0]['crossed'])
        r = seen[1]
        self.assertEqual((r['tick'],r['phase'],r['push'],r['body']), (3,'lift',2,2))
        self.assertEqual((r['forecast_mm'],r['peak_mm']), (8.,30.))
        report = summarize([seen])
        self.assertEqual(report['failed_under_10'], 1)
        self.assertEqual(report['by_push'][2]['at_risk'], 0)

    def test_probe_and_no_crossing(self):
        self.state[2,1,0] = .021
        self.assertEqual(self.run_trace()[0]['route'], 'probe')
        self.state[:] = 0.
        self.assertEqual(summarize([self.run_trace()])['breaches'], 0)

    def test_inconsistent_clock(self):
        self.commands[2] = 0
        with self.assertRaises(ValueError):
            self.run_trace()
