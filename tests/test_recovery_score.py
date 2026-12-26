"""V88 roster, cold-start safety, controller interventions and stability checks."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL
from recovery_lab import robot, score, score_replay
from recovery_lab.score_protocol import (CONTROLS, DESIGN, FAMILIES, INTERVENTIONS, changes,
                                        outcomes, roster, second_push, sensitivity, stability,
                                        targets, verify_cases, verify_schedule, winners)


def search():
    pool = []
    for j in range(4):
        f = dict(first=[.4,min(j,2)*.01,.48,.0,.45],feasible=j>0,body=0,
                 costs=dict.fromkeys(INTERVENTIONS,float(j)))
        pool.append(f)
    pool[2]['first'] = pool[1]['first'].copy()
    pool[2]['costs']['v82'] = 0.
    pool[3]['costs']['nosafe'] = 0.
    return dict(review=pool,deployed='full',selected_index=1,issued=pool[1]['first'],
                verified=4,allowed=3,queue_length=1,selected_body=0,stroke=1,unsafe_removed=2,
                drive_rays=3,drive_reviewed=True,drive_feasible=False,drive_selected=False,
                safe_rays=2,safe_reviewed=True,safe_feasible=True,safe_selected=True,
                recovery_rays=0,recovery_reviewed=False,recovery_feasible=False,recovery_selected=False)


def horizon():
    option = dict(safety_cost_m=.005,recovery_cost_m=0.,hazard=.2)
    h = dict(safe_rays=1,recovery_rays=0,safe_proposals=[[.43,.01,.50,.02,.38]],
             recovery_proposals=[],learning=dict(mode='full'),finalists=[option],
             screened=6,unsafe_removed=2)
    return h


class Registry(unittest.TestCase):
    def test_groups_disjoint(self):
        counts = robot.independence()
        self.assertEqual((counts['v88_gate'],counts['v88']),(12,120))
        self.assertEqual((len(roster('paired')),len(roster('ablate'))),(108,12))
        self.assertEqual(verify_schedule(robot,'ablate')[1],CONTROLS)
        self.assertNotIn('gate',DESIGN)
        layouts = [dict(block='paired',split=s,case=i,full={},v46={}) for s,i in roster('paired')]
        study = dict(layouts=108,cases=layouts)
        verify_cases(study,'paired')
        layouts[-1] = layouts[-2]
        with self.assertRaises(ValueError):
            verify_cases(study,'paired')

    def test_geometry(self):
        for block in ('gate',*DESIGN):
            _,groups,source = robot.protocol(block)
            for s in groups:
                tiles = robot.arm_layout(s,block)
                for i,(pose,_,_) in enumerate(source(s)):
                    axes = Rotation.from_quat(pose[:,3:]).as_matrix()[:,:2,:2]
                    xy = [c@r.T+p[:2] for c,r,p in zip(tiles,axes,pose)]
                    for a,b in combinations(range(3),2):
                        basis = np.hstack([axes[a],axes[b]])
                        distance = np.abs((xy[a][:,None]-xy[b][None])@basis)
                        width = sum(np.abs(axes[j].T@basis).sum(0) for j in (a,b))*CELL/2
                        self.assertTrue((distance>=width).any(axis=2).all(), (block,s,i,a,b))

    def test_replay_coverage(self):
        counts = {(b,s):len(m)*len(list(t)) for _,b,s,m,t in score_replay.jobs(Path('.'))}
        self.assertEqual(counts,{(b,s):n for b,n in [('paired',54),('ablate',15)] for s in FAMILIES})
        with self.assertRaises(ValueError):
            list(score_replay.jobs(Path('.'),'ablate','high',3,'nosafe'))
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'),publish=True,block='paired')

    def test_integer_success_cutoffs(self):
        search_time = dict(decisions=1,p95_ms=100.,p95_under_100_ms=False)
        summary = dict(trials=108,search=search_time,all_calls=search_time,
                       work=dict(by_push={'5':dict(search=search_time)}))
        for count,lo,hi in [(53,False,False),(54,True,False),(59,True,False),(60,True,True)]:
            result = targets(dict(summary,successes=count))
            self.assertEqual((result['at_least_50_percent'],result['at_least_55_percent']),(lo,hi))
            self.assertFalse(result['all_calls_p95_under_100_ms'])


class Selection(unittest.TestCase):
    def test_duplicate_first_action(self):
        s = search()
        effect = changes(s)
        self.assertTrue(effect['v82']['queue'])
        self.assertFalse(effect['v82']['command'])
        self.assertTrue(effect['nosafe']['command'])
        self.assertFalse(effect['nosafe']['body'])
        self.assertNotEqual(winners(s['review'])['full'],0)

    def test_stable_ties(self):
        s = search()
        s['review'][3]['costs']['nosafe'] = 1.
        self.assertFalse(changes(s)['nosafe']['command'])

    def test_corrupt_bid(self):
        for key,value in [('verified',2),('selected_index',3),('issued',[0]*5),('selected_body',1)]:
            with self.assertRaises(ValueError):
                changes(dict(search(),**{key:value}))
        s = search()
        s['review'][0]['costs'].pop('v82')
        with self.assertRaises(ValueError):
            changes(s)

    def test_stops_remain_in_denominator(self):
        s = search()
        stop = dict(search(),review=[],selected_index=None,queue_length=0,issued=None,verified=0,allowed=0)
        rows = [dict(searches=[s]),dict(searches=[stop]),dict(searches=[])]
        stats = sensitivity(rows,2)
        self.assertEqual((stats['searches'],stats['selected'],stats['layouts']),(2,1,1))
        self.assertEqual(stats['changed']['nosafe']['commands'],1)
        self.assertEqual(sensitivity(rows,3)['searches'],0)
        with self.assertRaises(ValueError):
            changes(dict(stop,issued=s['issued']))

    def test_phase_and_disabled_terms(self):
        h = horizon()
        score.validate(h,1,'full')
        with self.assertRaises(ValueError):
            score.validate(h,2,'full')
        with self.assertRaises(ValueError):
            score.validate(dict(h,learning={'mode':'nosafe'}),1,'nosafe')
        with self.assertRaises(ValueError):
            score.validate(h,1,'v46')
        for key,value in [('hazard',1.1),('safety_cost_m',.031),('recovery_cost_m',-.001)]:
            t = deepcopy(h)
            t['finalists'][0][key] = value
            with self.assertRaises(ValueError):
                score.validate(t,1,'full')

    def test_wrong_proposal_list(self):
        for key,value in [('safe_proposals',[]),('safe_rays',-1),('safe_proposals',[[0]*4])]:
            with self.assertRaises(ValueError):
                score.validate(dict(horizon(),**{key:value}),1,'full')


class Physics(unittest.TestCase):
    def test_boundary_after_lift(self):
        state = np.zeros((6,3,13))
        state[1,1,0] = .020
        state[3,2,1] = .02001
        z = dict(state=state,ticks=[0,2,5],command_id=[0,0,1,1,1],phase=[0,2,3,4,5])
        self.assertEqual(score.crossing(z,3),dict(tick=3,push=2,phase='lift',body=2))
        with self.assertRaises(ValueError):
            score.crossing(z,None)
        z['command_id'][2] = 0
        with self.assertRaises(ValueError):
            score.crossing(z,3)

    def test_irreversible_breach(self):
        shots = [dict(peak_mm=x,cumulative_peak_mm=y) for x,y in ((20,20),(21,21),(1.,21))]
        row = dict(strokes=shots,peak_mm=21,first_breach_tick=123,final_mm=1.,success=False,
                   crossing=dict(push=2,tick=123,phase='lift'),status='planner stop')
        info = outcomes([row])
        self.assertEqual(info['counts']['breach'],1)
        self.assertEqual(info['by_push'][1],dict(first=1,at_risk=1))
        self.assertEqual(info['by_push'][2],dict(first=0,at_risk=0))
        with self.assertRaises(ValueError):
            outcomes([dict(row,success=True)])

    def test_risk_population(self):
        def single(p,peak):
            return dict(strokes=[{},dict(peak_mm=peak)],second_probability=p,
                        searches=[dict(stroke=1,measured_peak_mm=peak)])
        stats = second_push([single(.2,21.),single(.1,20.),single(1.,18.),dict(strokes=[{}])])
        self.assertAlmostEqual(stats['brier'],(.64+.01+1.)/3)
        self.assertEqual((stats['n'],stats['breaches'],stats['above_threshold'],stats['caught']),(3,1,2,1))
        self.assertEqual(stats['bins'][-1]['n'],1)
        self.assertIsNone(second_push([])['brier'])
        with self.assertRaises(ValueError):
            second_push([single(float('nan'),21.)])

    def test_stability_needs_support_and_upper_bound(self):
        def audit(n,upper):
            w = dict(steps=[{}]*3+[dict(rotation_after_deg=8.)])
            cases = [dict(split=FAMILIES[i%4],windows=[w]) for i in range(n)]
            four = dict(windows=n,rotation_deg=dict(after_ci95=[5.,upper]))
            return stability(dict(cases=cases,all={'4':four}))['stable_under_10_deg']
        self.assertFalse(audit(0,9.))
        self.assertFalse(audit(29,9.))
        self.assertFalse(audit(30,10.))
        self.assertTrue(audit(30,9.99))
