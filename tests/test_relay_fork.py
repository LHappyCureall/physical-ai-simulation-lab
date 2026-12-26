"""Ensure the physical follow-up uses no outcomes to choose interventions."""
from unittest import TestCase
from relay_lab import fork


def fixture(same=False):
    a,b = [.4,0.,.5,.02,.4],[.4,0.,.5,.04,.4]
    pool = [dict(commands=[a],feasible=True,cost_m=.02,base_cost_m=.01),
            dict(commands=[a if same else b],feasible=True,cost_m=.01,base_cost_m=.02),
            dict(commands=[b],feasible=False,cost_m=-.2,base_cost_m=-.2)]
    return dict(commands=pool[1]['commands'],horizon=dict(finalists=pool,selected=1,
                                                         relay=dict(prior=0,rescued=False)))


class Fork(TestCase):
    def test_distinct_first_command(self):
        p = fixture()
        self.assertEqual(fork.changed(p),(1,0))
        self.assertIsNone(fork.changed(fixture(True)))
        p['horizon']['relay']['rescued'] = True
        self.assertIsNone(fork.changed(p))

    def test_one_per_stage_and_layout(self):
        rows = [[{},fixture(),fixture(),fixture(),fixture()] for _ in range(5)]
        self.assertEqual([(i,k+1) for i,k,_,_ in fork.select(rows)],[(0,4),(1,5),(2,2),(3,3)])
        rows[0][3]['horizon']['selected'] = 0
        with self.assertRaises(ValueError):
            list(fork.select(rows))

    def test_policy_swap_keeps_its_own_pair(self):
        p = fixture()
        spec = dict(order=fork.SWAP,selected=1,alternative=0)
        first = fork.intervene(p,'updated',spec,None,None)
        self.assertEqual(first['commands'],p['commands'])
        self.assertNotIn('forced_choice',p)
        with self.assertRaises(ValueError):
            fork.intervene(p,'factual',spec,None,None)
        for index in (1,2):
            with self.assertRaises(ValueError):
                fork.intervene(p,'seed',dict(spec,alternative=index),None,None)
