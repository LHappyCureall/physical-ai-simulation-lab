"""Test first-command comparisons independently of continuation counts."""
import unittest

from drive_lab.margins import margin, summary
from drive_lab.score_protocol import INTERVENTIONS


class MarginTests(unittest.TestCase):
    def test_same_command_and_rejected_actions(self):
        def offer(x, full, legacy, ok=True):
            costs = dict.fromkeys(INTERVENTIONS, full)
            costs['v74'] = legacy
            return dict(first=[x, 0., .4, .02, .41], body=0, feasible=ok, costs=costs)
        a = offer(.2, .004, .008)
        b = offer(.2, .005, .006)
        rejected = offer(.1, 0., 0., False)
        c = offer(.3, .010, .005)
        s = dict(stroke=3, review=[a, b, rejected], deployed='full', verified=3, allowed=2,
                 selected_index=0, selected_body=0, issued=a['first'], queue_length=2)
        self.assertIsNone(margin(s))
        s.update(review=[a, b, rejected, c], verified=4, allowed=3)
        measured = summary([margin(s)])
        self.assertEqual(measured['switched'], 1)
        self.assertEqual(measured['median_margin_mm'], 6.)
        self.assertEqual(measured['median_nonzero_shift_mm'], 7.)
