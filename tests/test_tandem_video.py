"""The featured films must distinguish a reranking from separate executions."""
from unittest import TestCase

from tandem_render import pick,ranking


def trial(full,prior,changes=(),intended=0):
    return dict(full=dict(success=full,second=intended),v46=dict(success=prior,second=0),changes=changes)


def event(push=2,body=0):
    return dict(push=push,original_body=0,executed_body=body)


def decision():
    cmds = [[.4,0.,.45,0.,.5]]
    raw = dict(cost_m=.004,base_cost_m=.001,commands=cmds,body=0,feasible=True)
    initial = dict(total_m=.002,lateral_m=0.,world_m=0.,learn_m=.001,radius_deg=None,tail_prob=None)
    fees = dict(total_m=.004,joint_m=.001,geometry_m=.001,spill_m=0.,value_m=0.,forecast=None)
    return dict(commands=cmds,horizon=dict(finalists=[raw],body=0,selected=0,
                lateral=dict(prior=0,rows=[initial]),
                tandem=dict(prior=0,rows=[fees],mode='full',world_skipped=False)))


class FilmEvidence(TestCase):
    def test_selected_comparisons(self):
        switch = trial(True,False,[event(body=1)],1)
        loss = trial(False,True,[event(3)])
        queue = [trial(True,True,[event(body=2)]),trial(True,False,intended=1),
                 trial(True,False,[event()]),loss,switch]
        self.assertEqual(pick(queue,'gain'),(switch,3))
        self.assertEqual(pick(queue,'loss'),(loss,1))
        self.assertIs(pick(queue[:3],'gain')[0],queue[2])
        with self.assertRaises(ValueError):
            pick(queue[:3],'loss')

    def test_skipped_estimate_differs_from_zero_risk(self):
        p = decision()
        self.assertIsNone(ranking(p)[2]['tail_prob'])
        h = p['horizon']
        h['tandem']['world_skipped'] = True
        h['lateral']['rows'][0]['tail_prob'] = 0.
        with self.assertRaises(ValueError):
            ranking(p)

    def test_total_and_action_agree(self):
        p = decision()
        p['horizon']['tandem']['rows'][0]['spill_m'] = .001
        with self.assertRaises(AssertionError):
            ranking(p)
        with self.assertRaises(ValueError):
            ranking(dict(decision(),commands=[[0.]*5]))
