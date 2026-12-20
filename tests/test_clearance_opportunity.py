"""Paired proposal check on synthetic late decisions."""
import unittest

import numpy as np
from clearance_lab.opportunity import available,summarize


def plan(feasible,selected):
    rows = [dict(feasible=ok,path=[[[error,0.]]]) for ok,error in zip(feasible,[.006,.010,.013])]
    return dict(horizon=dict(selected=selected,finalists=rows,levels=[dict(proposed=7)],extra_rays=2))


class TestOpportunity(unittest.TestCase):
    def test_best_over_feasible_queues(self):
        p = available(plan([False,True,True],2),np.zeros(2))
        self.assertTrue(p['hit'])
        self.assertEqual((p['best_mm'],p['selected_mm']),(10.,13.))
        with self.assertRaises(ValueError):
            available(plan([False,True,True],0),np.zeros(2))

    def test_empty_and_bidirectional_changes(self):
        empty = available(plan([False]*3,None),np.zeros(2))
        self.assertIsNone(empty['best_mm'])
        self.assertFalse(empty['hit'])
        hit = available(plan([True]*3,0),np.zeros(2))
        pair = [dict(push=5,full=a,noexpand=b,pass_joint=i==0,changed=True)
                for i,(a,b) in enumerate([(hit,empty),(empty,hit)])]
        s = summarize(pair)
        self.assertEqual(s['4']['searches'],0)
        self.assertEqual(s['5']['gained'],s['5']['lost'])
        self.assertEqual(s['5']['actual_pass_if_gained'],1)
        self.assertEqual(s['5']['actual_pass_if_lost'],0)
