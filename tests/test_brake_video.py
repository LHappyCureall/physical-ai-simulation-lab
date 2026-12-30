"""V144 displays only servo observations available by the current frame."""
import unittest
import numpy as np
from tools.brake_video import brake_clock,poster,feedback


class Film(unittest.TestCase):
    def setUp(self):
        self.z = dict(phase=np.tile([0,1,2,2,2,3,4,5],3),ticks=np.arange(0,25,8),
                      studio_ticks=np.arange(0,25,2),servo_ticks=[10,12,13,18])
        self.events = [[],[dict(tick=t,latched=t>0,trim_mm=2.*t,forecast_mm=20.) for t in (0,2,3)],
                       [dict(tick=0,latched=False,trim_mm=0.,forecast_mm=21.)]]

    def test_match_and_reset(self):
        rows = brake_clock(self.z,self.events)
        self.assertIsNone(feedback(rows,1,9))
        self.assertEqual(feedback(rows,1,11)['global_tick'],10)
        self.assertTrue(feedback(rows,1,13)['latched'])
        self.assertIsNone(feedback(rows,2,16))

    def test_poster_prefers_an_actual_intervention(self):
        rows = brake_clock(self.z,self.events)
        self.assertEqual(self.z['studio_ticks'][poster(self.z,rows)],12)

    def test_reject_missing_or_inconsistent_servo(self):
        self.events[1][0]['trim_mm'] = .01
        self.assertRaises(ValueError,brake_clock,self.z,self.events)
        self.events[1][0]['trim_mm'] = 0.
        self.z['servo_ticks'][0] = 11
        self.assertRaises(ValueError,brake_clock,self.z,self.events)
