"""V132. A new queue need not imply a different push. Unissued proposals have no labels."""
from unittest import TestCase

import numpy as np

from focus_lab.learn_audit import review, summarize


def fixture():
    def scores(advantage):
        return dict(advantage=np.array(advantage), return_value=np.zeros(2),
                    peak_mm=np.ones(2)*10., breach=np.ones(2)*.1)

    anchor = scores([0., 0.])
    parent = scores([0., 0.])
    update = scores([-.5, .5])
    candidates, rows = [], []
    for i, change in enumerate([.002, -.002]):
        cost = .01 + i*.001 + change
        a, b = ({k:float(p[k][i]) for k in p} for p in (anchor, update))
        candidates.append(dict(body=0, feasible=True, cost_m=cost, commands=[[i]],
                               early124=dict(**a, fee_m=0.), learn128=dict(**b, fee_m=change),
                               learn130=dict(parent_fee_m=0., update_m=change)))
        rows.append(dict(fee_m=0., blocked=False, total_m=cost))
    tandem = dict(rows=[dict(total_m=.01), dict(total_m=.011)])
    return (dict(horizon=dict(tandem=tandem, finalists=candidates, selected=1),
                 descent128=dict(prior=0, proposed=1, selected=1, rows=rows)),
            anchor, parent, update)


class TestPricingReplay(TestCase):
    def test_actor_can_flip_the_immediate_command(self):
        plan, *models = fixture()
        row = review(plan, *models)
        self.assertTrue(row['without']['command'])
        self.assertTrue(row['without_actor']['command'])
        self.assertEqual(row['before']['advantage'], 0.)
        self.assertEqual(row['after']['advantage'], .5)
        summary = summarize([dict(row, split='low', case=0, peak_mm=21.)])
        self.assertEqual(summary['breaches'], 1)
        self.assertEqual(summary['at_bound'], 2)
        self.assertEqual(summary['without']['issued_as_proposed'], 1)
        plan['horizon']['finalists'][1]['commands'] = [[0]]
        row = review(plan, *models)
        self.assertTrue(row['without']['queue'])
        self.assertFalse(row['without']['command'])

    def test_veto_and_withdrawal(self):
        plan, *models = fixture()
        d = plan['descent128']
        d['rows'][0]['blocked'] = True
        self.assertFalse(review(plan, *models)['without']['queue'])
        d['selected'] = plan['horizon']['selected'] = None
        row = review(plan, *models)
        self.assertNotIn('after', row)
        self.assertEqual(summarize([row])['issued'], 0)
        d['rows'][1]['blocked'] = True
        with self.assertRaises(ValueError):
            review(plan, *models)
        d['proposed'] = None
        self.assertEqual(review(plan, *models)['allowed'], 0)

    def test_reject_edited_increment(self):
        plan, *models = fixture()
        plan['horizon']['finalists'][0]['learn130']['update_m'] = 0.
        with self.assertRaises(AssertionError):
            review(plan, *models)
