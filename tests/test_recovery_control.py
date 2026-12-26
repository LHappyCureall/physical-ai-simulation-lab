import tempfile
import unittest
from pathlib import Path

import numpy as np

from reach_lab import contact
from recovery_lab import criteria, robot, safety
from recovery_lab.promotion import active
from recovery_lab.search import probes


class Decisions(unittest.TestCase):
    def test_gate_boundaries_and_rollback(self):
        def stats(n,k,b=1,p95=90.):
            return dict(layouts=n,successes=k,breaches=b,p95_ms=p95)
        gate = criteria.gate(stats(12,4),stats(12,6))
        self.assertTrue(all(gate.values()))
        self.assertFalse(all(criteria.gate(stats(12,5),stats(12,6)).values()))
        def pick(trial,upper=9.,n=30,keep=True):
            return criteria.select(gate,stats(108,50),trial,upper,n,keep)['default']
        self.assertEqual(pick(stats(108,54)),'full')
        for args in [(stats(108,53),),(stats(108,54,2),),(stats(108,54,1,100.),),
                     (stats(108,54),10.),(stats(108,54),8.,29),(stats(108,54),8.,31,False)]:
            self.assertEqual(pick(*args),'v46')
        with self.assertRaises(ValueError):
            criteria.gate(stats(12,4),stats(11,7))
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(active(Path(d)),'v46')

    def test_recovery_clearance(self):
        for s in robot.FAMILIES:
            state,goal,_ = robot.protocol('gate')[2](s)[0]
            geometry = contact.frame(state,robot.arm_layout(s,'gate'))
            for remaining in range(1,5):
                cmd = probes(state,state,goal,geometry,.3,remaining)
                self.assertTrue(0<len(cmd)<=5)
                self.assertTrue(contact.screen(geometry,cmd,.007).all())
            self.assertEqual(len(probes(state,state,state[0,:2],geometry,.25,3)),0)

    def test_hazard_uses_only_first_step(self):
        state,goal,_ = robot.protocol('gate')[2]('low')[0]
        w = np.zeros(len(safety.FIELDS))
        w[1] = 1.
        def p(peak,tail):
            f = dict(raw_peaks_mm=[[peak,tail]]*5,commands=[[.34,0.,.43,0.,.41]],body=0,sigma_mm=1.)
            return safety.predict(w,[f],state,state,goal,.3,.2)[0]
        self.assertLess(p(5.,99.),p(15.,1.))
        self.assertEqual(p(5.,1.),p(5.,99.))
