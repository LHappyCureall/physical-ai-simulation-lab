from unittest import TestCase
import numpy as np

from descent_lab.shadow import confusion, outcomes, summarize


class TestShadow(TestCase):
    def test_camera_clock_and_action_boundaries(self):
        phase = np.repeat([0, 1, 2, 3], [156, 96, 4, 3])
        q = np.zeros((len(phase)+1, 3, 4))
        q[:, :, 3] = 1.
        q[-1, 2] = [.5, 0., 0., np.sqrt(.75)]
        hand = np.zeros((len(phase), 3))
        hand[[155, 252], 1] = .4
        self.assertFalse(outcomes(phase, hand, q)['contact'])
        hand[251, 2] = .05
        self.assertEqual(outcomes(phase, hand, q)['offset'], 96)
        hand[156, 1] = .05
        self.assertEqual(outcomes(phase, hand, q)['offset'], 1)
        self.assertAlmostEqual(outcomes(phase, hand, q)['peak_deg'], 60.)
        phase[251] = 0
        with self.assertRaises(ValueError):
            outcomes(phase, hand, q)

    def test_thresholds_are_fixed_and_events_can_overlap(self):
        rows = [dict(split='low', case=1, initial_deg=0., vertical_mm=1.2, swept_mm=1.199,
                     p45=.35, contact=True, peak_deg=45.),
                dict(split='low', case=1, initial_deg=0., vertical_mm=4., swept_mm=1.20,
                     p45=.34, contact=False, peak_deg=0.)]
        v = summarize(rows)
        self.assertEqual(v['vertical']['fn'], 1)
        self.assertEqual(v['swept']['tp'], 1)
        self.assertEqual(v['tilt']['tp'], 1)
        self.assertEqual(v['either']['tp'], 1)
        self.assertEqual(v['either']['tn'], 1)
        self.assertEqual(v['layouts'], 1)
        self.assertIsNone(confusion([], [])['sensitivity'])
        with self.assertRaises(ValueError):
            confusion([True], [])
