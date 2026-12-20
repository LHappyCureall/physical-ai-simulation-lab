import unittest

import numpy as np

from passage_lab import inspect_pairs, robot, terminal
from reach_lab import contact


class Diagnostic(unittest.TestCase):
    def test_broad_sweep_preserves_geometry_screen(self):
        s, g, _ = robot.protocol('paired')[2]('dev')[0]
        layout = robot.arm_layout('dev')
        u = terminal.rays(s, g, layout)
        self.assertGreater(len(u), 0)
        self.assertLessEqual(len(u), 1045)
        self.assertTrue(contact.screen(contact.frame(s, layout), u).all())
        self.assertEqual(len(np.unique(u, axis=0)), len(u))

    def test_never_claim_a_central_hit_with_unsafe_side_lane(self):
        miss = np.array([[.003]*5, [.005]*5, [.01]*5])
        miss[1, 1] = .011
        peaks = np.full_like(miss, .020)
        peaks[0, 4] += .000001
        result = terminal.summarize(np.ones((3, 5)), miss, peaks)
        self.assertEqual((result['central'], result['all_five']), (2, 1))
        self.assertEqual(result['best']['miss_mm'][0], 5.)
        self.assertEqual(result['best']['miss_mm'][1], 11.)

    def test_empty_and_invalid_lanes(self):
        empty = np.empty((0, 5))
        result = terminal.summarize(empty, empty, empty)
        self.assertIsNone(result['best'])
        with self.assertRaises(ValueError):
            terminal.summarize(empty, empty, np.empty((0, 4)))
        with self.assertRaises(ValueError):
            terminal.summarize(np.ones((1, 5)), np.ones((1, 5)), np.full((1, 5), np.nan))

    def test_single_inline_payload(self):
        html = inspect_pairs.page({'rows': ['</script>']})
        self.assertEqual(html.count('</script>'), 1)
        self.assertNotIn('/*PAYLOAD*/', html)
        self.assertNotIn('<script src=', html)
