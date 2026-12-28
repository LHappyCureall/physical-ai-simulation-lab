"""CPU-only tests for V116 matched scoring, contact provenance and guarded lift timing."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from refine_lab.score import _servo
from reserve_lab import robot,score,score_protocol as rules,score_replay,servo


def decision():
    u = [.4,.1,.47,.1,.4]
    pool = [dict(first=u,body=0,feasible=True,early=True,generated=False,
                 costs=dict.fromkeys(rules.INTERVENTIONS,.01))]
    q = dict(active=True,offered=1,kept=1,candidates=[u],selected=True,protected=True,
             reach=dict(success=.6,shortfall_mm=5.,progress_mm=20.,urgency=.40))
    v = dict(mode='full',candidates=2,indices=[0,1],scores_mm=[1.,2.],device='cuda',
             cap=28,retained=2,hypotheses=5,adaptive=True,support=None,cutoff=None,
             allow_neighbor=True,cautious=False,uncertain=False,fallback=False,
             generated=0,kept=0,proposals=[],selected=False)
    return dict(stroke=2,stage='align',queue_length=1,planning_ms=65.,deployed='full',
                selected_index=0,prior_index=0,tandem_index=0,body=0,verified=1,allowed=1,
                issued=u,review=pool,reserve=q,vector=v,raw_first_peak_mm=12.,requested_hz=30.,
                fees=dict(generated=False,total_m=.01,radius_deg=None,tail_prob=None,world_skipped=False),
                angular=dict(source='single',radius_deg=12.,tail_prob=.13))


def trial(s):
    return dict(searches=[s],success=True,peak_mm=10.,servo=[dict(stroke=2,hz=30.,lift=True)])


class ReserveAudit(TestCase):
    def test_frozen_thresholds(self):
        a = dict(successes=81,trials=108,breaches=5,all_calls=dict(decisions=411,p95_ms=80.))
        self.assertFalse(rules.targets(a,a)['over_75_percent'])
        self.assertFalse(rules.targets(a,a)['all_calls_p95_under_80_ms'])
        self.assertTrue(rules.targets(dict(a,successes=82),a)['over_75_percent'])
        self.assertEqual(rules.deadline([79.9,80.,81.])['at_least_80_ms'],2)
        four = dict(windows=30,rotation_deg=dict(after=8.,after_ci95=[7.,10.]),yaw_deg=dict(after=6.))
        self.assertFalse(rules.rotation_targets(four)['stable_under_10_deg'])
        four['rotation_deg']['after_ci95'][1] = 9.99
        self.assertTrue(rules.rotation_targets(four)['stable_under_10_deg'])
        self.assertFalse(rules.rotation_targets(dict(four,windows=29))['stable_under_10_deg'])

    def test_matched_roster(self):
        self.assertEqual(rules.verify_schedule(robot,'gate')[1],('v112','full'))
        self.assertEqual(rules.verify_schedule(robot,'ablate')[1],
                         ('noearly','nolift','norisk','fixed','full'))
        records = {(block,s):len(modes)*len(list(r)) for _,block,s,modes,r in score_replay.jobs(Path('.'))}
        self.assertEqual(records,{(b,s):n for b,n in [('paired',54),('ablate',15)] for s in robot.FAMILIES})
        cases = [dict(block='paired',case=i,split=s,v112={},full={}) for s,i in rules.roster('paired')]
        rules.verify_cases(dict(layouts=108,cases=cases),'paired')
        cases[1]['v46'] = cases[1].pop('v112')
        with self.assertRaises(ValueError):
            rules.verify_cases(dict(layouts=108,cases=cases),'paired')

    def test_reach_trigger_boundaries(self):
        s = decision()
        rules.validate_record(s,'full')
        s['reserve']['reach']['urgency'] = .3999
        with self.assertRaises(ValueError):
            rules.validate_record(s,'full')
        s['reserve']['reach']['shortfall_mm'] = 6.
        rules.validate_record(s,'full')
        for key,val in [('selected',False),('protected',False),('kept',0),('offered',2)]:
            bad = deepcopy(s)
            bad['reserve'][key] = val
            with self.assertRaises(ValueError):
                rules.validate_record(bad,'full')

    def test_trigger_mode_and_timing(self):
        for k in (1,4):
            with self.assertRaises(ValueError):
                rules.validate_record(dict(decision(),stroke=k),'full')
        s = decision()
        s['vector']['mode'] = 'noearly'
        with self.assertRaises(ValueError):
            rules.validate_record(s,'noearly')
        with self.assertRaises(ValueError):
            rules.validate_record(decision(),'v112')

    def test_exact_candidate_source(self):
        s = decision()
        r = trial(s)
        self.assertEqual(rules.screening([r],'full')['all']['selected'],0)
        self.assertEqual(rules.early([r])['issued'],1)
        s['review'][0]['first'] = [.4,.1,.47000001,.1,.4]
        with self.assertRaises(ValueError):
            rules.validate_record(s,'full')
        with self.assertRaises(ValueError):
            rules.validate_record(dict(decision(),requested_hz=15.),'full')
        with self.assertRaises(ValueError):
            rules.screening([dict(trial(decision()),servo=[])],'full')

    def test_replaced_plan_cannot_issue_early_contact(self):
        s = decision()
        s['rescue'] = dict(primary=dict(review=deepcopy(s['review'])),retained=1)
        with self.assertRaises(ValueError):
            rules.validate_record(s,'full')
        s['review'][0]['early'] = s['reserve']['selected'] = False
        rules.validate_record(s,'full')

    def test_baseline_checks_reference_intervals(self):
        s = decision()
        data = dict(cases=[dict(split='low',case=0,v112=trial(s))])
        u = dict(radius_deg=9.,tail_prob=.1,radius_reference_deg=12.,tail_reference_prob=.13)
        forecasts = [dict(split='low',case=0,windows=[dict(push=3,steps=[u])])]
        self.assertEqual(rules.compare_live(data,'v112',forecasts),1)
        u['radius_reference_deg'] += .001
        with self.assertRaises(ValueError):
            rules.compare_live(data,'v112',forecasts)

    def test_exact_lift_phase_boundaries(self):
        # Each phase tick maps to the following state, including the final lift tick.
        state = np.zeros((13,3,7))
        state[9:11,1,0] = [.020,.021]
        row = dict(peak_mm=21.,strokes=[dict(peak_mm=0.),dict(peak_mm=21.)],
                   servo=[dict(stroke=1,tick=9,hz=30.)],crossing=dict(push=2,phase='lift'))
        z = dict(state=state,phase=np.tile(np.arange(6),2),ticks=[0,6,12],
                 servo_delta=np.array([[.0002,0.]]))
        score.phases(row,z)
        self.assertEqual(row['strokes'][1]['through_push_mm'],20.)
        summary = rules.release([row])
        self.assertEqual((summary['lift_frames'],summary['lift_changed']),(1,1))
        self.assertAlmostEqual(summary['growth_p95_mm'],1.)
        row['crossing']['phase'] = 'push'
        with self.assertRaises(ValueError):
            rules.release([row])

    def test_sensor_clock(self):
        guard = servo.Guard(True,False)
        command = np.array([.4,.1,.47,.1,.4])
        offsets = np.arange(48,134,8)
        n = len(offsets)
        z = dict(actions=[command],phase=np.r_[np.full(96,2),np.full(38,3)],ticks=[0,134],
                 servo_ticks=offsets,servo_ms=np.ones(n),servo_delta=np.zeros((n,2)),
                 state=np.zeros((135,3,7)))
        for key,shape in [('rgb',(1,1,3)),('depth',(1,1)),('pose',(3,7))]:
            z[key] = np.zeros((1,*shape))
            z['servo_'+key] = np.zeros((n,*shape))
        with patch('refine_lab.score.estimate',return_value=np.zeros((3,7))), \
             patch('refine_lab.score._pose_error',return_value=[]):
            args = z,'full',[{}],()
            self.assertEqual(len(_servo(*args,select_servo=lambda *a:guard)),n)
            z['phase'][96] = 2
            with self.assertRaises(ValueError):
                _servo(*args,select_servo=lambda *a:guard)
