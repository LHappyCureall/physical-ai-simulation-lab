import unittest
from tools.steady_credit import decision


class CreditTests(unittest.TestCase):
    def test_reranked_then_withdrawn(self):
        def row(delta, cost):
            prior = dict(gain=0., dual=0., prob=0.)
            branch = dict(support=True, mean=delta, sd=.01, change=delta)
            return dict(rl=dict(prior=prior, branch=branch), rl_m=-.01*delta,
                        total_m=cost-.01*delta, blocked=False)
        a, b, blocked = row(0., .01), row(.1, .0104), row(.1, .001)
        blocked['blocked'] = True
        review = dict(rows=[a, b, blocked], selected=0, proposed=1)
        plan = dict(descent128=review, commands=[[1]])
        r = decision(plan)
        self.assertEqual((r['valid'], r['repriced'], r['reranked']), (2, 1, 1))
        self.assertEqual((r['issued'], r['issued_update'], r['proposal_survived']), (1, 0, 0))
        review['selected'] = 1
        self.assertEqual(decision(plan)['proposal_survived'], 1)
        review['selected'] = 2
        with self.assertRaises(ValueError):
            decision(plan)

    def test_stops(self):
        self.assertFalse(any(decision(dict(commands=[])).values()))
        with self.assertRaises(ValueError):
            decision(dict(commands=[[1]]))
