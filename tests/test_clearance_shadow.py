"""The rejected-network diagnostic must stay separate from controller qualification."""
from types import SimpleNamespace
import unittest

import numpy as np

from clearance_lab import learn, robot, shadow, shadow_score as score


class TestRollbackDiagnostic(unittest.TestCase):
    def test_locked_candidate_and_protocol(self):
        shadow.validate(shadow.MODEL)
        with self.assertRaises(ValueError):
            shadow.validate(robot.MODEL)
        for name in ('qualify','paired','round1','round2'):
            with self.assertRaises(ValueError):
                shadow.protocol(name)
        modes,splits,make = shadow.protocol('ablate')
        self.assertEqual(modes,('full',))
        original,known,source = robot.protocol('ablate')
        self.assertEqual(len(original),5)
        self.assertEqual(splits,known)
        self.assertEqual(tuple(splits),shadow.FAMILIES)
        for split in shadow.FAMILIES:
            self.assertEqual(len(make(split)),3)
            for left,right in zip(make(split),source(split),strict=True):
                for a,b in zip(left,right,strict=True):
                    np.testing.assert_array_equal(a,b)

    def test_reject_partial_or_altered_capture(self):
        args = dict(model=shadow.MODEL,split='low',count=None,studio=False,modes=['full'],renders=6)
        for changed in (dict(split='test'),dict(count=1),dict(studio=True),
                        dict(modes=['noadapt']),dict(renders=5)):
            with self.assertRaises(ValueError):
                shadow.run(SimpleNamespace(**{**args,**changed}))

    def test_logged_winner_recomputed_without_outcomes(self):
        model = learn.load(robot.MODEL)
        stem = robot.ROOT/'qualify/low/full-000'
        result = score.local_changes(stem,model,model)
        self.assertGreater(result['post_probe'],0)
        self.assertEqual(result['changed_pushes'],[])

    def test_paired_counts_and_completeness(self):
        def result(hit):
            return dict(success=hit, peak_mm=20., final_mm=5. if hit else 15.,
                        abs_transverse_mm=0.,abs_longitudinal_mm=5. if hit else 15.,
                        shortfall_mm=5. if hit else 15.,searches=[dict(planning_ms=100.)],
                        swap=dict(post_probe=1,changed_pushes=[]))
        cases = [dict(split=s,case=i,retained=result(i==0),rejected=result(i<=1),
                      repeat=result(i==0)) for s,i in score.roster('ablate')]
        summary = score.summarize(cases)
        self.assertEqual(summary['rejected_vs_retained']['gained'],4)
        self.assertEqual(summary['repeat_vs_retained']['gained'],0)
        self.assertEqual(summary['totals']['rejected']['at_least_100_ms'],12)
        self.assertEqual(summary['totals']['retained']['breaches'],0)
        with self.assertRaises(ValueError):
            score.summarize(cases[:-1])
        with self.assertRaises(ValueError):
            score.summarize(cases[1:]+[cases[-1]])


if __name__=='__main__':
    unittest.main()
