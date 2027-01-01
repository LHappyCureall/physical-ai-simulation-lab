import unittest
from tools.pulse_review import contrasts, evaluate, percentile, verdict
from pulse_lab.effects import paired


class Review(unittest.TestCase):
    def test_metrics(self):
        self.assertAlmostEqual(percentile([30,20,40]),39.)
        self.assertTrue(verdict(dict(final_mm=10.,peak_mm=20.),10.,20.))
        self.assertFalse(verdict(dict(final_mm=1.,peak_mm=20.01),10.,20.))
        with self.assertRaises(ValueError):
            verdict(dict(final_mm=float('nan'),peak_mm=0.),10.,20.)
        with self.assertRaises(ValueError):
            evaluate([])

    def test_switches(self):
        r = dict(v168_pass=0,full_pass=1)
        self.assertEqual(contrasts([r]*4,'v168'),(4,0,.125))
        a,b = dict(success=True,breach=False),dict(success=False,breach=True)
        trials = [dict(full=a,v168=b)]*4
        s = paired(trials,'v168')
        self.assertEqual([s['exact_p'],s['avoided_breaches']],[.125,4])
