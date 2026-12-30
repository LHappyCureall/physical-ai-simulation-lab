import unittest
from repeat_lab import criteria,robot


class PanelTests(unittest.TestCase):
    def test_counterbalance(self):
        for block in ('gate','paired'):
            modes,splits,generate = robot.protocol(block)
            first = []
            for key in splits:
                for i in range(len(generate(key))):
                    ordered = robot.order(modes,key,i)
                    self.assertCountEqual(ordered,('full','v144'))
                    first.append(ordered[0])
            self.assertEqual(2*first.count('full'),len(first))
        self.assertEqual(robot.independence()['v148'],120)

    def test_gates(self):
        def panel(n,hits):
            def score(p):
                return dict(layouts=n,successes=p,breaches=1,p95_ms=70.)
            return dict(full=score(hits),v144=score(hits-1))
        gate,main = panel(12,7),panel(108,82)
        self.assertEqual(criteria.review(gate,main,12,30,9.99,12)['default'],'full')
        for params in ((11,30,9.,12),(12,29,9.,12),(12,30,10.,12),(12,30,9.,11)):
            self.assertEqual(criteria.review(gate,main,*params)['default'],'v46')
        self.assertEqual(criteria.review(gate,panel(108,81),12,31,9.,12)['default'],'v46')
        main['full']['p95_ms'] = 80.
        self.assertEqual(criteria.review(gate,main,12,31,9.,12)['default'],'v46')
