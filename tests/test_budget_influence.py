import unittest
import numpy as np

from budget_lab.influence import alternatives, summarize


class TestInfluence(unittest.TestCase):
    def test_fourth_obstacle_with_no_finish(self):
        a = dict(cost_m=.009,budget_cost_m=.015,body=1,feasible=True,commands=[[1]],
                 path=[[[.020,0]]],policy_cost_delta_m=0.,underpush_cost_m=0.)
        b = dict(a,cost_m=.001,budget_cost_m=0.,body=0)
        blocked = dict(b,cost_m=-.1,feasible=False)
        h = dict(finalists=[a,b,blocked],selected=1)
        x = np.zeros((3,2))
        picks = alternatives(h,4,np.zeros(2),x,x)
        self.assertEqual(picks['no_surcharge'],0)
        self.assertEqual(picks['no_network'],1)
        self.assertNotIn(2,picks.values())
        a.update(cost_m=-.003,budget_cost_m=.003,commands=[[1],[2]],predicted_hit_mass=.5,
                 path=[[[.020,0]],[[.010,0]]])
        h['selected'] = 0
        self.assertEqual(alternatives(h,4,np.zeros(2),x,x)['seed'],0)
        a['predicted_hit_mass'] = .49
        with self.assertRaises(AssertionError):
            alternatives(h,4,np.zeros(2),x,x)

    def test_summary_counts_commands_not_queues(self):
        row = dict(push=4,neighbor=False,can_move_neighbor=True,can_push_target=True,
                   only_one_command=False,other_indices={'no_actor':1,'seed':2},changed=['seed'])
        r = summarize([dict(decisions=[row])])
        self.assertEqual(r['total']['changed'],{'no_actor':0,'seed':1})
        self.assertEqual(r['by_push']['5']['executed'],0)
        self.assertEqual(r['by_push']['4']['both_bodies'],1)
