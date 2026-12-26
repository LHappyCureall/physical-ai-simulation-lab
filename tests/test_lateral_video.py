"""Validate the lateral meter, selection order and recorded ranking evidence without Kit."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from lateral_render import cross_track, lateral_info, pick


def candidate(success,base,margin,side=False,changed=False):
    return dict(full=dict(success=success,margin_mm=margin),v46=dict(success=base,margin_mm=0.),
                changes=[3] if changed else [],side=[3] if side else [],offered=[3])


class FilmEvidence(TestCase):
    def test_lateral_sign_under_rotation(self):
        start = np.array([.4,-.1])
        points = start+np.array([[0.,0.],[.04,.03],[.08,-.02],[.10,0.]])
        for basis in (np.eye(2),np.array([[0.,1.],[-1.,0.]])):
            xy = points@basis
            side,normal = cross_track(dict(state=xy[:,None,:],goal=xy[-1]))
            np.testing.assert_allclose(side,[0.,30.,-20.,0.],atol=1.e-10)
            np.testing.assert_allclose(normal,[0.,1.]@basis)
        with self.assertRaises(ValueError):
            cross_track(dict(state=points[:,None,:],goal=points[0]))

    def test_paired_outcome_then_side_then_order(self):
        gain = candidate(True,False,1.,side=True)
        loss = candidate(False,True,-2.,side=True)
        study = [candidate(True,True,3.,side=True),candidate(True,False,2.,changed=True),
                 candidate(False,True,-3.),gain,loss,candidate(True,False,1.5,side=True)]
        choice,count,unique = pick(study,'gain')
        self.assertIs(choice,gain)
        self.assertEqual((count,unique),(3,True))
        self.assertEqual(pick(study,'loss'),(loss,2,True))
        control = candidate(False,False,-1.)
        self.assertEqual(pick([gain,control],'loss'),(control,1,False))

    def test_require_reproducible_action_and_scores(self):
        commands = [[0.,.1,.2,.3,.4]]
        fees = dict(side=True,total_m=.003,radius_deg=24.,tail_prob=.07,
                    lateral_m=.001,world_m=0.,learn_m=0.)
        plan = dict(commands=commands,horizon=dict(
            finalists=[dict(base_cost_m=.002,cost_m=.003,side=True,
                            commands=commands,body=0,feasible=True)],
            selected=0,body=0,lateral=dict(mode='full',prior=0,rows=[fees])))
        self.assertEqual(lateral_info(plan)[2],fees)
        for bad in [dict(side=False),dict(radius_deg=-1.),dict(tail_prob=1.2),dict(world_m=.0001)]:
            corrupted = deepcopy(plan)
            corrupted['horizon']['lateral']['rows'][0].update(bad)
            with self.assertRaises((ValueError,AssertionError)):
                lateral_info(corrupted)
        with self.assertRaises(ValueError):
            lateral_info(dict(plan,commands=[[0.]*5]))
