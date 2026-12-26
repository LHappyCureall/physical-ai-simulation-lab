"""Ensure overlapping angular forecasts are scored by layout and by horizon."""
from pathlib import Path
from unittest import TestCase,skipIf
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires the frozen V90 stack')
class Coverage(TestCase):
    def setUp(self):
        from lateral_lab.spin_audit import measure
        self.measure = measure
        self.control = dict(rate=.25,radius_deg=30.)
        self.draws = np.array([[0,1,2],[2,2,2],[0,0,0],[1,1,1]])
        self.rows = [dict(index=0,prior=32.,error=30.,radius=30.,p=.5),
                     dict(index=0,prior=20.,error=40.,radius=30.,p=.6),
                     dict(index=1,prior=26.,error=22.,radius=28.,p=.1)]

    def test_duplicate_windows(self):
        data = self.measure(self.rows,self.control,self.draws)
        self.assertEqual(data['layouts'],2)
        self.assertEqual(data['windows'],3)
        self.assertEqual(data['radius']['covered_windows'],2)
        self.assertEqual(data['radius']['covered_layouts'],1)
        self.assertEqual(data['radius']['layout_rate'],.5)
        self.assertEqual(data['introduced'],1)
        self.assertEqual(data['caught'],1)
        self.assertEqual(data['extreme'],1)
        self.assertAlmostEqual(data['brier']['mean'],(.5**2+.4**2+.1**2)/3.)
        self.assertAlmostEqual(data['current']['mean'],92./3.)
        self.assertAlmostEqual(data['improvement']['mean'],-14./3.)

    def test_unchanged_point_comparison(self):
        wide = [dict(r,radius=45.) for r in self.rows]
        small = self.measure(self.rows,self.control,self.draws)
        large = self.measure(wide,self.control,self.draws)
        self.assertEqual(large['radius']['covered_layouts'],2)
        self.assertEqual(large['constant'],small['constant'])
        for k in ('current','earlier','brier_gain','expected','improvement'):
            self.assertEqual(large[k],small[k])

    def test_invalid_predictions(self):
        for change in [dict(radius=-1.),dict(error=181.),dict(p=1.01),dict(error=float('nan'))]:
            with self.assertRaises(ValueError):
                self.measure([dict(self.rows[0],**change)],self.control,self.draws)
        self.assertEqual(self.measure([],self.control,self.draws),dict(layouts=0,windows=0))

    def test_groups_use_selected_actions(self):
        from lateral_lab.spin_audit import by_action
        def log(second,third):
            choices = [dict(body=0),dict(body=1),dict(body=0,side=True)]
            return dict(plans=[{}]+[dict(horizon=dict(selected=j,finalists=choices))
                                    for j in (second,third,0,0)])
        rows = [dict(self.rows[j],split='west',case=j,index=j,push=2) for j in (0,1)]
        with patch('lateral_lab.spin_audit.read',side_effect=[log(0,2),log(1,0)]):
            groups = by_action(Path('.'),rows)
        self.assertEqual(groups['side_used']['indices'],[0])
        self.assertEqual(groups['side_unused']['indices'],[1])
        self.assertEqual(groups['second_neighbor']['extreme'],1)
        self.assertEqual(groups['second_target']['extreme'],0)
