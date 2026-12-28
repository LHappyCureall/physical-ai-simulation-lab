"""V120 score and all-tick 3D diagnostics. CPU only."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np

from finale_lab import robot,score,score_protocol as rules,score_replay


def decision():
    u = [.4,.1,.47,.1,.4]
    fields = dict(tip=.14,tip_m=.008*.14,return_m=-.006*(.135+.055-.08*7./15.),
                  success=.65,return_value=.1,miss_mm=7.,tilt_prob=[[.00734,.00734,0.]]*3)
    pool = [dict(first=u,body=0,feasible=True,early=False,generated=False,depth=2,
                 costs=dict.fromkeys(rules.INTERVENTIONS,.01),finish120=fields)]
    q = dict(active=False,offered=0,kept=0,candidates=[],selected=False,protected=True,
             reach=dict(success=.6,shortfall_mm=5.,progress_mm=20.,urgency=.30))
    v = dict(mode='full',candidates=2,indices=[0,1],scores_mm=[1.,2.],device='cuda',
             cap=28,retained=2,hypotheses=5,adaptive=True,support=None,cutoff=None,
             allow_neighbor=True,cautious=False,fallback=False,uncertain=False,
             generated=0,kept=0,proposals=[],selected=False)
    return dict(stroke=3,stage='align',queue_length=2,planning_ms=65.,deployed='full',
                cap=2,selected_index=0,prior_index=0,tandem_index=0,body=0,verified=1,allowed=1,
                terminal120=dict(joint=True,value=True,guard=True,remaining=2,parent_count=3,child_count=12),continuation=list(u),
                issued=u,review=pool,reserve=q,vector=v,raw_first_peak_mm=12.,requested_hz=15.,
                fees=dict(generated=False,total_m=.01,radius_deg=None,tail_prob=None,world_skipped=False),
                angular=dict(source='single',radius_deg=12.,tail_prob=.13))


def trial(s):
    return dict(searches=[s],success=True,peak_mm=10.,servo=[dict(stroke=3,hz=15.,lift=True)],
                actions=[s['issued']]*4+[list(s['continuation'])])


class FinaleAudit(TestCase):
    def test_matched_roster(self):
        self.assertEqual(rules.verify_schedule(robot,'gate')[1],('v116','full'))
        self.assertEqual(rules.verify_schedule(robot,'ablate')[1],
                         ('noreturn','notip','nospin','fixed','full'))
        records = {(block,s):len(modes)*len(list(r)) for _,block,s,modes,r in score_replay.jobs(Path('.'))}
        self.assertEqual(records,{(b,s):n for b,n in [('paired',54),('ablate',15)] for s in robot.FAMILIES})
        cases = [dict(block='paired',case=i,split=s,v116={},full={}) for s,i in rules.roster('paired')]
        rules.verify_cases(dict(layouts=108,cases=cases),'paired')
        cases[1]['v46'] = cases[1].pop('v116')
        with self.assertRaises(ValueError):
            rules.verify_cases(dict(layouts=108,cases=cases),'paired')

    def test_joint_planning_and_follow_through(self):
        s = decision()
        r = trial(s)
        rules.screening([r],'full')
        a = rules.terminal120([r])
        self.assertEqual((a['joint_calls'],a['paired_queues'],a['joint_issued'],a['joint_followed']),(1,1,1,1))
        r['actions'][4][2] += .001
        self.assertEqual(rules.terminal120([r])['joint_followed'],0)
        r['actions'].pop()
        self.assertEqual(rules.terminal120([r])['joint_reached_fifth'],0)
        with self.assertRaises(ValueError):
            rules.validate_record(dict(s,cap=1),'full')
        with self.assertRaises(ValueError):
            rules.validate_record(dict(s,queue_length=1),'full')

    def test_mode_isolation(self):
        s = decision()
        s['vector']['mode'] = 'noreturn'
        with self.assertRaises(ValueError):
            rules.validate_record(s,'noreturn')
        s['terminal120'].update(value=False,joint=False,parent_count=0,child_count=0)
        s['review'][0]['finish120'].update(success=None,return_value=None,miss_mm=None,return_m=0.)
        rules.validate_record(s,'noreturn')
        with self.assertRaises(ValueError):
            rules.validate_record(decision(),'v116')
        with self.assertRaises(ValueError):
            rules.validate_record(decision(),'nospin')

    def test_tipping_warning_cadence(self):
        s = decision()
        q = s['review'][0]['finish120']
        q.update(tip=.15,tip_m=.008*.15,tilt_prob=[[.0074,.0074,0.]]*3)
        with self.assertRaises(ValueError):
            rules.validate_record(s,'full')
        rules.validate_record(dict(s,requested_hz=30.),'full')
        s['terminal120']['guard'] = False
        s['vector']['mode'] = 'notip'
        with self.assertRaises(ValueError):
            rules.validate_record(s,'notip')
        q['tip_m'] = 0.
        rules.validate_record(s,'notip')

    def test_recount_terminal_costs(self):
        for k in ('tip','tip_m','return_m','miss_mm','success','return_value'):
            s = decision()
            s['review'][0]['finish120'][k] += .0001
            with self.assertRaises(ValueError):
                rules.validate_record(s,'full')
        s = decision()
        s['terminal120']['child_count'] = 13
        with self.assertRaises(ValueError):
            rules.validate_record(s,'full')

    def test_fixed_pool_effects_respect_feasibility(self):
        s = decision()
        other = deepcopy(s['review'][0])
        other['costs']['full'] = .011
        other['finish120']['tip_m'] = .007
        s['review'].append(other)
        self.assertFalse(rules.changed(s,'tip_m'))
        other['first'][1] += .002
        self.assertTrue(rules.changed(s,'tip_m'))
        self.assertFalse(rules.changed(s,'return_m'))
        other['feasible'] = False
        self.assertFalse(rules.changed(s,'tip_m'))

    def test_tilt_is_separate_from_xy_success(self):
        z = dict(state=np.zeros((13,3,7)),phase=np.tile(np.arange(6),2),ticks=np.array([0,6,12]))
        xyz = z['state']
        xyz[:,:,6] = 1.
        xyz[4,2,[4,6]] = (-2**-.5,-2**-.5)
        xyz[4,2,1] = .017
        xyz[8:,0,[3,6]] = (np.sin(np.pi/6),np.cos(np.pi/6))
        r = dict(strokes=[{},{}],status='budget',physics_ticks=12,success=True,peak_mm=17.)
        score.tipping(r,z)
        a = rules.tip([r])
        self.assertEqual((a['tilted'],a['tilted_at_end'],a['tilted_passes'],a['tilted_failures']),(1,1,1,0))
        self.assertEqual((a['target'],a['neighbor'],a['first_phases']),(1,1,{'lift':1}))
        self.assertAlmostEqual(r['tip']['first']['drift_mm'],17.)
        self.assertAlmostEqual(r['tip']['end_deg'][0],60.)
        self.assertAlmostEqual(r['tip']['end_deg'][2],0.)
        r['tip']['first']['push'] = 2
        with self.assertRaises(ValueError):
            rules.tip([r])

    def test_quaternion_norm_and_sign(self):
        state = np.zeros((4,3,7))
        z = dict(state=state,phase=np.array([0,1,2]),ticks=np.array([0,3]))
        row = dict(strokes=[{}])
        with self.assertRaises(ValueError):
            score.tipping(row,z)
        state[:,:,6] = -1.
        state[1,1,[5,6]] = [1.,0.]
        score.tipping(row,z)
        self.assertIsNone(row['tip']['first'])

    def test_baseline_and_nospin_compare_reference(self):
        for mode in ('v116','nospin'):
            s = decision()
            data = dict(cases=[dict(split='low',case=0,**{mode:trial(s)})])
            u = dict(radius_deg=9.,tail_prob=.1,radius_reference_deg=12.,tail_reference_prob=.13)
            forecasts = [dict(split='low',case=0,windows=[dict(push=4,steps=[u])])]
            self.assertEqual(rules.compare_live(data,mode,forecasts),1)
            u['radius_reference_deg'] += .001
            with self.assertRaises(ValueError):
                rules.compare_live(data,mode,forecasts)
