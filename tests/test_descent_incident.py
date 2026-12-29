"""Reconstruct the near miss and the narrow approach from archived inputs."""
from unittest import TestCase
import numpy as np

from descent_lab import checkpoint,incident,planner,recovery,robot


class TestLegacyDescent(TestCase):
    def test_high_one_nominal_gap_and_learned_overlap(self):
        r = incident.incident()
        self.assertAlmostEqual(r['vertical_mm'][1],3.,places=2)
        self.assertLess(r['forecast']['gap_mm'][1],-2.)
        self.assertGreater(r['forecast']['p45'],.35)
        self.assertEqual([r['start']+r[k] for k in ('contact','cross','tip','advance')],
                         [2107,2107,2119,2149])

    def test_archived_contact_checks_one_new_approach(self):
        _,z = checkpoint.source('low',16)
        folder = robot.v124.ROOT/'paired/low'
        with np.load(folder/'scan.npz') as scan:
            layout = [scan[f'cells_{i}'] for i in range(3)]
        obs = z['observed'][4]
        p,args = recovery.prepared(obs,layout)
        with np.load(folder/'full-016.npz') as old:
            tcp = old['tcp'][old['ticks'][4]+200]
        self.assertTrue(planner.preflight(p,obs,200,*args,tcp=tcp))
        q = p['descent128']
        self.assertNotEqual(q['prior'],q['selected'])
        self.assertEqual(q['selected'],2)
        self.assertEqual(q['unforced'],2)
        self.assertEqual(p['commands'],p['horizon']['finalists'][2]['commands'])
