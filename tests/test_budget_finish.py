import unittest
import numpy as np
from budget_lab.finish import classify


class TestFinish(unittest.TestCase):
    def test_predictive_failure_categories(self):
        def candidate(x,feasible):
            return dict(path=[[[x,0.]]],commands=[[1]],feasible=feasible)
        h = dict(finalists=[candidate(.02,True),candidate(.01,False)],selected=0)
        def result(pass_joint=False,breach=False):
            return classify(h,np.zeros(2),pass_joint,breach)['result']
        self.assertEqual(result(),'no_predicted_hit')
        self.assertEqual(result(True),'pass')
        self.assertEqual(result(False,True),'breach')
        h['finalists'][1]['feasible'] = True
        self.assertEqual(result(),'hit_not_selected')
        h['selected'] = 1
        self.assertEqual(result(),'forecast_miss')
        h['finalists'][1]['feasible'] = False
        with self.assertRaises(ValueError):
            result()
