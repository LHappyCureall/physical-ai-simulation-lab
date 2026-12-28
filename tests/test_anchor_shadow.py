from copy import deepcopy
from unittest import TestCase

from anchor_lab.shadow import response,summary


class ShadowSearch(TestCase):
    def setUp(self):
        self.v = dict(fallback=True,proposals=[dict(command=[1.,2.])],generated=1,
                      device='cuda',support=.55,cutoff=.61,scores_mm=[12.,23.],selected=False)
        self.actual = dict(commands=[[2.,3.]],horizon=dict(vector=self.v,finalists=[]))
        self.trial = dict(split='low',case=2,fallback=True,feasible=None)
        self.other = deepcopy(self.actual)
        self.other['horizon']['vector']['fallback'] = False
        self.other['horizon']['finalists'] = [dict(generated=True,feasible=True)]

    def test_feasible_but_not_selected(self):
        row = response(self.actual,self.other,self.trial)
        self.assertTrue(row['supported'])
        self.assertFalse(row['selected'] or row['changed'])
        stats = summary([row],.61,.70)
        self.assertEqual((stats['feasible_skipped'],stats['learned_would_win']),(1,0))
        self.assertIsNone(stats['auc'])

    def test_new_action_or_stop(self):
        self.other['commands'] = [[1.,2.]]
        self.other['horizon']['vector']['selected'] = True
        row = response(self.actual,self.other,self.trial)
        self.assertTrue(row['changed'] and row['selected'])
        self.other['commands'] = []
        self.other['horizon']['finalists'] = []
        self.other['horizon']['vector']['selected'] = False
        stop = response(self.actual,self.other,self.trial)
        s = summary([row,stop],.61,.70)
        self.assertEqual((s['different'],s['stop_instead'],s['auc']),(2,1,.5))

    def test_censoring_and_input_consistency(self):
        with self.assertRaises(ValueError):
            response(self.actual,self.other,dict(self.trial,feasible=False))
        self.v['proposals'][0]['command'][1] += 1.
        with self.assertRaises((ValueError,AssertionError)):
            response(self.actual,self.other,self.trial)
