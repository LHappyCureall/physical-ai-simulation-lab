import unittest

from belief_lab.changes import first_difference


class Changes(unittest.TestCase):
    def test_stop_vs_command(self):
        a = [[0.,0.,.04,0.,.4]]
        self.assertIsNone(first_difference(a,a))
        self.assertEqual(first_difference(a,a+a),dict(push=2,kind='stop'))
        b = [[0.,0.,.04,0.,.41]]
        d = first_difference(a+b,a+a)
        self.assertEqual(d['kind'],'command')
        self.assertEqual(d['push'],2)
        self.assertEqual(d['delta_mm'],0.)
        self.assertAlmostEqual(d['duration_ms'],-10.)

    def test_position_and_roundoff(self):
        a = [[.04,0.,.04,.04,.4]]
        b = [[.043,0.,.044,.04,.4]]
        self.assertAlmostEqual(first_difference(a,b)['delta_mm'],5.)
        b[0][0],b[0][2] = .040000001,.04
        self.assertIsNone(first_difference(a,b))
