import unittest
import numpy as np

from stage_lab.access import compare
from stage_lab.approach import resolve


class ContactAudit(unittest.TestCase):
    def test_relative_cells(self):
        pair = ('101'+'0'*32,'110'+'0'*32)
        counts = compare([pair])
        self.assertEqual(counts['open_in_both'],1)
        self.assertEqual(counts['predicted_only'],1)
        self.assertEqual(counts['observed_only'],1)
        self.assertAlmostEqual(counts['pooled_iou'],1/3)
        self.assertEqual(compare([('1'*35,'0'*35)])['completely_blocked'],1)
        self.assertIsNone(compare([('0'*35,'0'*35)])['pooled_iou'])

    def test_last_goal_axis(self):
        # The push is toward positive world y, so remaining travel is y.
        goal = np.array([0.,0.])
        start = np.array([0.,-.04])
        for end,name in [((0,-.011),'short'),((0,.011),'long'),((.014,0),'lateral'),
                         ((.009,.009),'diagonal'),((0,-.01),'recovered')]:
            result = resolve(start,np.asarray(end),goal,False)
            self.assertEqual(result['outcome'],name)
            self.assertAlmostEqual(result['forward_mm'],-1000*end[1])
        self.assertEqual(resolve(start,goal,goal,True)['outcome'],'breach')
        with self.assertRaises(ValueError):
            resolve(goal,start,goal,False)
