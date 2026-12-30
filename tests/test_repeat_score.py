import unittest
import numpy as np
from repeat_lab.score import outcome, inspect
from repeat_lab.twins import first
from tools.repeat_review import p95,review


class EvidenceTests(unittest.TestCase):
    def test_thresholds_and_transient(self):
        x = np.zeros((5,3,13))
        goal = np.array([.010,0])
        x[1,1,0] = .020
        self.assertTrue(outcome(x,goal)['success'])
        x[1,1,0] = .02001
        self.assertEqual(outcome(x,goal)['first_breach'],1)
        x[1,1,0] = 0.
        x[4,0,:2] = [.010,.012]
        self.assertEqual(outcome(x,goal)['failure'],'lateral')

    def test_issued_checks_and_gpu_counts(self):
        with self.assertRaises(ValueError):
            inspect(dict(commands=[[1]]),1,'full')
        m = dict(device='cuda',width=4,lanes=3,screen_cells=12)
        sample = dict(commands=[],horizon=dict(budget148=m))
        self.assertEqual(inspect(sample,1,'full')['budget'],m)
        m['screen_cells'] = 13
        with self.assertRaises(ValueError):
            inspect(sample,1,'full')

    def test_first_different_tick(self):
        a = np.array([1.,np.nan,3.])
        self.assertIsNone(first(a,a,[1,2,3],[1,2,3]))
        self.assertEqual(first(a,a,[10,11,12],[10,11,13]),12)
        self.assertEqual(first(a,a[:2],range(3),range(2)),2)
        self.assertEqual(first(a,a[::-1],range(3),range(3)),0)

    def test_portable_review(self):
        for n in (1,6,100):
            self.assertAlmostEqual(p95(range(n)),np.percentile(range(n),95))
        with self.assertRaises(ValueError):
            review([])
        with self.assertRaises(ValueError):
            review([],float('nan'))
