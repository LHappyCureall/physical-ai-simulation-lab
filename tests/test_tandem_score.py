"""V100 paired and fixed-pool evidence, confidence and schedule invariants."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tandem_lab import robot, score, score_replay
from tandem_lab.planner import exposure
from tandem_lab.score_protocol import (CONTROLS,INTERVENTIONS,changes,compare_live,
    intervention,interventions,joint,opportunity,prices,reference_uncertainty,roster,sensitivity,tradeoff,
    verify_cases,verify_schedule,world_active,winners)


def command(y=0.):
    return [.4,y,.47,y,.4]


def second_search():
    # V46 chooses a target command. V98 picks another queue with the same
    # first command. V100 changes the touched body. The cheapest queue is unsafe.
    pool = [dict(first=command(.01),body=0,feasible=i!=3,
                 costs=dict.fromkeys(INTERVENTIONS,c)) for i,c in enumerate((.014,.013,.012,.005))]
    pool[0]['costs'].update(base=.01,nosecond=.01)
    pool[1]['costs'].update(prior=.009,nojoint=.009)
    pool[2].update(first=command(-.016),body=1)
    return dict(stroke=1,review=pool,issued=command(-.016),queue_length=3,verified=4,allowed=3,
                body=1,fees=dict(forecast=[.75,8.,4.,19.,.4],world_skipped=False),
                selected_index=2,prior_index=0,tandem_index=1)


class Validation(TestCase):
    def test_registry_and_replay(self):
        self.assertEqual(verify_schedule(robot,'ablate')[1],CONTROLS)
        self.assertEqual({(b,s):len(m)*len(list(rows)) for _,b,s,m,rows in score_replay.jobs(Path('.'))},
                         {(b,s):n for b,n in [('paired',54),('ablate',15)] for s in robot.FAMILIES})
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'),block='paired',publish=True)
        with self.assertRaises(ValueError):
            list(score_replay.jobs(Path('.'),'ablate','east',0,'v46'))

    def test_pair_completeness(self):
        items = [dict(block='paired',split=s,case=i,v46={},full={}) for s,i in roster('paired')]
        panel = dict(layouts=108,cases=items)
        verify_cases(panel,'paired')
        items[-1] = items[-2]
        with self.assertRaises(ValueError):
            verify_cases(panel,'paired')

    def test_two_layers(self):
        s = second_search()
        self.assertEqual(winners(s['review'])['prior'],1)
        self.assertTrue(changes(s)['base']['body'])
        self.assertTrue(changes(s)['prior']['command'])
        self.assertEqual(sensitivity([dict(searches=[s])],2)['changed']['nojoint']['commands'],1)
        s['review'][1].update(first=command(-.016),body=1)
        self.assertFalse(changes(s)['prior']['command'])
        self.assertTrue(changes(s)['prior']['queue'])
        for k,v in [('tandem_index',2),('selected_index',0),('issued',command(.2)),('allowed',2)]:
            with self.assertRaises(ValueError):
                changes(dict(s,**{k:v}))

    def test_term_removal(self):
        fees = dict(total_m=.020,prior_m=.012,joint_m=.003,geometry_m=.002,spill_m=.001,
                    value_m=.002,world_m=-.001)
        costs = prices(.013,fees,1)
        self.assertAlmostEqual(costs['nojoint'],.014)
        self.assertAlmostEqual(costs['noworld'],.021)
        self.assertAlmostEqual(costs['nolearn'],.018)
        self.assertEqual(costs['nosecond'],.013)
        self.assertEqual(prices(.01,fees,2)['nosecond'],.02)

    def test_distinct_feasible_gap(self):
        s = second_search()
        a = opportunity(s)
        self.assertEqual(a['unique_commands'],2)
        self.assertTrue(a['both_bodies'])
        self.assertAlmostEqual(a['base_gap_mm'],2.)
        self.assertAlmostEqual(a['adjustment_span_mm'],4.)
        s['review'][2]['feasible'] = False
        self.assertIsNone(opportunity(s)['base_gap_mm'])
        self.assertFalse(opportunity(s)['both_bodies'])

    def test_geometry_and_forecast_rebuilt(self):
        obs,goal = np.zeros((2,3,7)),np.array([.4,0.])
        f = dict(commands=[command()],feasible=True,body=0,base_cost_m=.03,
                 path=[[[.38,.01]]],peak_mm=17.,sigma_mm=1.)
        base = dict(total_m=.03,lateral_m=0.,learn_m=0.,world_m=0.,side=False,
                    lateral_mm=None,return_value=None,radius_deg=None,tail_prob=None)
        g,b = exposure([f],obs[0],goal)[0]
        y = np.array([[.6,8.,4.,19.,.4]])
        f.update(cost_m=.03+g+b)
        result = dict(total_m=f['cost_m'],joint_m=0.,value_m=0.,geometry_m=g,spill_m=b,forecast=y[0].tolist())
        h = dict(finalists=[f],levels=[dict(proposed=1)],selected=0,
                 lateral=dict(mode='full',prior=0,rows=[base]),
                 tandem=dict(mode='full',prior=0,rows=[result],world_skipped=False))
        p = dict(horizon=h,commands=f['commands'],estimated_mass=.3,estimated_friction=.3)
        s = dict(stroke=1,verified=1,allowed=1,body=0,queue_length=1)
        with patch('tandem_lab.learn.predict',return_value=(np.zeros((1,2)),y)):
            score.review(s,p,'full',obs,goal,net=None)
            self.assertEqual(s['fees']['prior_m'],.03)
            for field,v in [('forecast',[.65,8.,4.,19.,.4]),('geometry_m',g-.001),('value_m',.002)]:
                bad = deepcopy(p)
                bad['horizon']['tandem']['rows'][0][field] = v
                with self.assertRaises((AssertionError,ValueError)):
                    score.review(s.copy(),bad,'full',obs,goal,net=None)

    def test_same_commands_can_follow_a_change(self):
        r = dict(actions=[command(),command(-.016)],success=True,peak_mm=15.,searches=[second_search()],
                 final_mm=8.,abs_longitudinal_mm=7.,abs_transverse_mm=3.,
                 strokes=[dict(miss_mm=45.),dict(miss_mm=8.)])
        c = dict(v46=dict(r,success=False),full=r)
        self.assertTrue(intervention(c)['changed_second'])
        self.assertFalse(intervention(c)['distinct_second'])
        self.assertEqual(interventions([c])['changed_body']['gained'],1)
        self.assertEqual(joint([r])['mae_mm']['peak_mm'],4.)
        self.assertEqual(joint([r])['brier'],.0625)
        self.assertIsNone(joint([dict(r,searches=[],actions=[command()])])['brier'])

    def test_confidence_timing(self):
        self.assertFalse(world_active('nosecond',1,2))
        self.assertTrue(world_active('nosecond',2,2))
        self.assertFalse(world_active('noworld',3,2))
        self.assertFalse(world_active('full',1,1))
        self.assertFalse(world_active('full',1,2,True))
        s = second_search()
        s['fees'].update(radius_deg=10.,tail_prob=.09)
        q = dict(cases=[dict(split='low',case=1,full=dict(searches=[s]))])
        first = dict(radius_deg=10.,tail_prob=.09,rotation_reference_deg=31.,
                     radius_reference_deg=30.,tail_reference_prob=.65)
        other = [dict(split='low',case=1,windows=[dict(push=2,steps=[first])])]
        self.assertEqual(compare_live(q,'full',other),1)
        self.assertEqual(reference_uncertainty(other)['1']['covered'],0)
        self.assertAlmostEqual(reference_uncertainty(other)['1']['tail_brier'],.35**2)
        s['fees']['radius_deg'] = 9.
        with self.assertRaises(ValueError):
            compare_live(q,'full',other)

    def test_millimeter_tradeoff_threshold(self):
        r = dict(abs_longitudinal_mm=3.,abs_transverse_mm=4.,peak_mm=15.)
        self.assertEqual(tradeoff(r,dict(r,peak_mm=14.)), 'better')
        self.assertEqual(tradeoff(r,dict(r,peak_mm=16.)), 'worse')
        self.assertEqual(tradeoff(r,dict(r,peak_mm=16.,abs_longitudinal_mm=2.)), 'mixed')
        self.assertEqual(tradeoff(r,dict(r,peak_mm=15.99,abs_transverse_mm=3.01)), 'within')
