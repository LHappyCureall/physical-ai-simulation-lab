"""The V96 restart panel is selected without consulting downstream outcomes."""
from unittest import TestCase

from lateral_lab import fork


def sample(side):
    u,v = [.4,.02,.42,.05,.4],[.42,.02,.42,.05,.4]
    pool = [dict(commands=[u],side=side,cost_m=.01,feasible=True),
            dict(commands=[v],side=not side,cost_m=.02,feasible=True),
            dict(commands=[v],side=not side,cost_m=-1.,feasible=False)]
    return dict(horizon=dict(lateral={'mode':'full'},side_proposed=2,selected=0,finalists=pool),
                commands=[u])


class Selection(TestCase):
    def test_no_infeasible_actions_or_duplicates(self):
        p = sample(False)
        self.assertEqual(fork.changed(p),(0,1))
        p['horizon']['finalists'][1]['commands'] = p['commands']
        self.assertIsNone(fork.changed(p))
        with self.assertRaises(ValueError):
            fork.intervene(p,'updated',dict(order=fork.SWAP,selected=0,alternative=2),None,None)

    def test_selected_side_first(self):
        items = [[{},{},sample(i==2),sample(False),sample(False)] for i in range(4)]
        self.assertEqual(list(fork.select(items)),[(2,2,0,1),(0,3,0,1),(1,4,0,1)])
        self.assertEqual(list(fork.unique([])),[])

    def test_supplement_uses_first_command_only(self):
        rows = [(1,2,2,0),(1,3,1,0),(3,4,7,2)]
        self.assertEqual(list(fork.first_per_layout(rows)),[rows[0],rows[2]])
        self.assertFalse(set(fork.SWAP+fork.MODES).intersection(fork.CONTROL))
