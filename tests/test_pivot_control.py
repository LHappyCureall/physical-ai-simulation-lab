import unittest
from pivot_lab import criteria, robot


class Release(unittest.TestCase):
    @staticmethod
    def panel(n,w):
        item = dict(layouts=n,breaches=1,successes=w,p95_ms=78.)
        return dict(v132=dict(item,successes=w-1),full=item)

    def test_strict_thresholds_and_fallback(self):
        gate = self.panel(12,7)
        def pick(panel,retained=True,n=30,upper=9.999):
            return criteria.review(gate,panel,retained,n,upper)['default']
        panel = self.panel(108,82)
        self.assertEqual(pick(panel),'full')
        self.assertEqual(pick(self.panel(108,81)),'v46')
        self.assertEqual(pick(panel,False),'v46')
        self.assertEqual(pick(panel,n=29),'v46')
        self.assertEqual(pick(panel,upper=10.),'v46')
        panel['full']['p95_ms'] = 80.
        self.assertEqual(pick(panel),'v46')
        panel['full'].update(p95_ms=75.,breaches=2)
        self.assertEqual(pick(panel),'v46')

    def test_population(self):
        for b,n in [('gate',3),('paired',27),('ablate',3)]:
            order,groups,make = robot.protocol(b)
            self.assertEqual(order,robot.CONTROLS if b=='ablate' else robot.PAIR)
            self.assertTrue(all(len(make(s))==n for s in groups))
