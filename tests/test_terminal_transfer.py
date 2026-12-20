import unittest
import numpy as np
from terminal_lab import transfer,robot


class TransferTest(unittest.TestCase):
    def test_single_variable(self):
        modes,settings,crossed = transfer.protocol('swap')
        self.assertEqual(modes,('v46','full'))
        primary = robot.protocol('paired')
        for s,t in [('low','high'),('high','low')]:
            self.assertEqual(settings[s][3],primary[1][s][3])
            self.assertEqual(settings[s][2],primary[1][t][2])
            old = primary[2](s)
            copies = crossed(s)
            self.assertEqual(len(copies),8)
            for j,(state,goal,props) in enumerate(copies):
                a,b,c = old[46+j]
                np.testing.assert_array_equal(a,state)
                np.testing.assert_array_equal(b,goal)
                np.testing.assert_array_equal(c[:,0],props[:,0])
                np.testing.assert_array_equal(c[1:],props[1:])
                self.assertEqual(props[0,1],settings[s][2])
                self.assertNotEqual(props[0,1],c[0,1])

    def test_reversals(self):
        good = dict(success=True,peak_mm=7.,final_mm=9.)
        miss = dict(success=False,peak_mm=23.,final_mm=5.)
        res = transfer.aggregate([dict(mode='full',low=good,high=miss),dict(mode='v46',low=miss,high=good)])
        self.assertEqual(res['full']['lost'],1)
        self.assertEqual(res['v46']['gained'],1)
        self.assertEqual(res['v46']['low']['breaches'],1)
