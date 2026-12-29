"""V124 tests for independent early-risk scoring, causal comparisons and offline recounts."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np

from guard_lab import early,robot,score,score_protocol as rules,score_replay


def intervention(mode='full',*,breach=.20,peak=14.,push=2,advantage=.1):
    command = [.4,.1,.47,.1,.4]
    outcome = dict(tip=.14,tip_m=.008*.14,return_m=0.,success=None,return_value=None,
                   miss_mm=None,tilt_prob=[[.00734,.00734,0.]]*3)
    pool = [dict(first=command,body=0,feasible=True,early=False,generated=False,depth=1,
                 costs=dict.fromkeys(rules.INTERVENTIONS,.01),finish120=outcome)]
    estimate = dict(success=.6,shortfall_mm=5.,progress_mm=20.,urgency=.30) if push==3 else None
    reserve = dict(active=False,offered=0,kept=0,candidates=[],selected=False,protected=True,
                   reach=estimate)
    support = .7 if push==2 else None
    v = dict(mode='full' if mode in ('v120','noearly') else mode,candidates=2,indices=[0,1],
             scores_mm=[1.,2.],device='cuda',cap=40 if mode=='fixed' else 28,retained=2,
             hypotheses=5,adaptive=mode!='fixed',support=support,cutoff=support,
             allow_neighbor=True,cautious=False,fallback=False,uncertain=False,
             generated=0,kept=0,proposals=[],selected=False)
    s = dict(stroke=push-1,stage='align',queue_length=1,planning_ms=65.,deployed='full',
             cap=2,selected_index=0,prior_index=0,tandem_index=0,body=0,verified=1,allowed=1,
             terminal120=dict(joint=False,value=False,guard=True,remaining=6-push,parent_count=0,child_count=0),
             issued=command,review=pool,reserve=reserve,vector=v,raw_first_peak_mm=12.,requested_hz=15.,
             fees=dict(generated=False,total_m=.01,radius_deg=None,tail_prob=None,world_skipped=False),
             angular=dict(source='single',radius_deg=12.,tail_prob=.13))
    if mode!='v120':
        a = dict(breach=breach,peak_mm=peak,return_value=.25,advantage=0. if mode=='nopair' else advantage)
        a['fee_m'] = 0. if mode=='noearly' else float(early.cost(a))
        a['alarm'] = mode!='noearly' and (breach>=.20 or peak>=17.)
        pool[0]['early124'] = a
        s['requested_hz'] = 30. if a['alarm'] else 15.
        s['guard124'] = rules.attribution(s,mode)
    return s


class GuardAudit(TestCase):
    def test_matched_roster(self):
        self.assertEqual(rules.verify_schedule(robot,'gate')[1],('v120','full'))
        self.assertEqual(rules.verify_schedule(robot,'ablate')[1],
                         ('noearly','nopair','nospin','fixed','full'))
        records = {(block,s):len(modes)*len(list(r)) for _,block,s,modes,r in score_replay.jobs(Path('.'))}
        self.assertEqual(records,{(b,s):n for b,n in [('paired',54),('ablate',15)] for s in robot.FAMILIES})
        cases = [dict(block='paired',case=i,split=s,v120={},full={}) for s,i in rules.roster('paired')]
        rules.verify_cases(dict(layouts=108,cases=cases),'paired')
        cases[1]['v116'] = cases[1].pop('v120')
        with self.assertRaises(ValueError):
            rules.verify_cases(dict(layouts=108,cases=cases),'paired')

    def test_controls_and_timing(self):
        for mode in ('v120',*rules.CONTROLS):
            for push in (2,3):
                s = intervention(mode,push=push)
                rules.validate_record(s,mode)
                servo = [dict(stroke=s['stroke'],hz=s['requested_hz'],lift=True)]
                if mode not in ('v120','noearly'):
                    servo[0]['brake_mm'] = 0.
                rules.screening([dict(searches=[s],servo=servo)],mode)
        with self.assertRaises(ValueError):
            rules.validate_record(intervention('v120'),'full')
        with self.assertRaises(ValueError):
            rules.validate_record(intervention('full'),'v120')
        s = intervention()
        s['stroke'] = 3
        with self.assertRaises(ValueError):
            rules.validate_record(s,'full')

    def test_predictor_boundaries(self):
        for p,x,hz in ((.1999,16.99,15.),(.2,16.,30.),(.01,17.,30.),(1.,51.,30.)):
            s = intervention(breach=p,peak=x)
            rules.validate_record(s,'full')
            self.assertEqual(s['requested_hz'],hz)
            a = s['review'][0]['early124']
            self.assertLessEqual(abs(a['fee_m']),.016)
            a['alarm'] = not a['alarm']
            with self.assertRaisesRegex(ValueError,'alarm'):
                rules.validate_record(s,'full')

    def test_bad_controls(self):
        s = intervention('nopair')
        s['review'][0]['early124']['advantage'] = .1
        with self.assertRaisesRegex(ValueError,'Pair term'):
            rules.validate_record(s,'nopair')
        s = intervention('noearly',push=3)
        s['reserve']['reach'] = None
        with self.assertRaises(ValueError):
            rules.validate_record(s,'noearly')
        s = intervention('noearly')
        s['review'][0]['early124']['fee_m'] = .0002
        with self.assertRaisesRegex(ValueError,'fee'):
            rules.validate_record(s,'noearly')
        s = intervention()
        s['guard124']['without']['command'] = True
        with self.assertRaisesRegex(ValueError,'intervention'):
            rules.validate_record(s,'full')

    def test_fee_removal_and_actor_removal(self):
        s = intervention(advantage=.95)
        other = deepcopy(s['review'][0])
        other['first'][1] += .001
        other['early124']['advantage'] = -.95
        other['early124']['fee_m'] = rules.fee(other['early124'])
        other['costs']['full'] += .004
        s['review'].append(other)
        for label in ('without','regression'):
            self.assertTrue(rules.attribution(s,'full')[label]['command'])
        other['feasible'] = False
        self.assertFalse(rules.without(s)['command'])
        other['feasible'] = True
        other['first'] = s['issued']
        self.assertFalse(rules.without(s)['command'])
        self.assertTrue(rules.without(s)['queue'])
        other['early124']['breach'] = .7
        self.assertAlmostEqual(rules.fee(other['early124'],False),.016)

    def test_alarm_not_additive_if_already_fast(self):
        s = intervention()
        self.assertTrue(s['guard124']['faster'])
        s['raw_first_peak_mm'] = 14.
        s['guard124'] = rules.attribution(s,'full')
        rules.validate_record(s,'full')
        self.assertFalse(s['guard124']['faster'])
        s['requested_hz'] = 15.
        with self.assertRaises(ValueError):
            rules.validate_record(s,'full')

    def test_attribution_counts_distinct_layouts(self):
        s,t = intervention(),intervention(push=3)
        actions = [s['issued']]*3
        row = dict(strokes=[dict(peak_mm=x) for x in (0.,25.,21.)],searches=[s,t],
                   crossing=dict(push=2),servo=[],success=False,actions=actions)
        g = rules.effects([row])
        self.assertAlmostEqual(g['brier'],.64)
        self.assertEqual(g['breaches'],2)
        self.assertEqual(g['early_breaches'],1)
        self.assertEqual(g['alarms'],2)
        self.assertEqual(g['by_push']['3']['issued'],1)
        self.assertEqual(g['peak_mae_mm'],9.)
        self.assertIsNone(rules.effects([])['brier'])
        row['actions'][1] = [0.]*5
        with self.assertRaises(ValueError):
            rules.effects([row])

    def test_verify_guard_reconstructs_prediction(self):
        raw = dict(commands=[[.4,.1,.47,.1,.4]],body=0,sigma_mm=.3,cost_m=.012,
                   raw_peaks_mm=[[3.]]*5,path=[np.tile([.48,0.,0.,0.,0.,0.,1.],(3,1))])
        poses = np.tile(raw['path'][0],(2,1,1))
        poses[:,1:,:2] += .1
        goal = np.array([.6,0.])
        net = dict(full={k:np.zeros(shape) for k,shape in early.SHAPES.items()})
        early.price([raw],net,poses[1],poses[0],goal,4,.3,'full')
        copy = {}
        score.confirm_guard([raw],[copy],1,'full',dict(early=net),poses,goal,.3)
        self.assertEqual(copy['early124'],raw['early124'])
        raw['early124']['breach'] += .01
        with self.assertRaises(AssertionError):
            score.confirm_guard([raw],[{}],1,'full',dict(early=net),poses,goal,.3)

    def test_alarm_feedback_comparison_is_frame_local(self):
        from guard_lab.servo import ApproachGuard
        s = intervention()
        s['review'][0]['body'] = 1
        cmd = np.array(s['issued'])
        policy = ApproachGuard(True)
        t = list(policy.schedule(cmd))
        trial = dict(searches=[s],servo=[dict(stroke=1,tick=i+2,lift=i>=96,hz=30.) for i in t])
        # The second visible approach estimate puts the red body on a 17 mm path.
        reset = np.tile([.4,0.,0.,0.,0.,0.,1.],(3,1))
        poses = np.stack([reset.copy() for _ in t])
        poses[:,1,0] += .013
        poses[0,1,0] -= .002
        expected = []
        goal = np.array([.55,0.])
        prior = np.zeros(2)
        for pose,i in zip(poses,t):
            prior = policy.feedback(pose,reset,reset,goal,cmd,reset,i,prior)
            expected.append(prior)
        z = dict(phase=np.zeros(200),ticks=[0,2,200],servo_ticks=np.array(t)+2,observed=[reset]*2,
                 actions=[cmd]*2,servo_pose=poses,servo_delta=np.array(expected),goal=goal)
        z['phase'][2:] = 2
        plans = [{},dict(commands=[cmd],predicted=[reset],horizon=dict(
            selected=0,finalists=[dict(s['review'][0],raw_peaks_mm=[[0.]]*5)],
            reserve=s['reserve'],warning=s['angular']))]
        score.brake_frames(z,trial,plans,'full')
        self.assertAlmostEqual(trial['servo'][1]['brake_mm'],1.8)
        self.assertEqual(sum(bool(f['brake_mm']) for f in trial['servo']),1)
        z['servo_delta'][1,0] = 0.
        with self.assertRaises(AssertionError):
            score.brake_frames(z,trial,plans,'full')

    def test_early_drift_uses_every_layout(self):
        clean = dict(crossing=None)
        late = dict(crossing=dict(push=4))
        early = dict(crossing=dict(push=3))
        cases = [dict(a=early,b=late),dict(a=late,b=clean),dict(a=early,b=clean),dict(a=early,b=early)]
        q = rules.exposure(cases,'a','b')
        self.assertEqual([q[k] for k in ('only_baseline','only_challenger','both','neither')],[2,0,1,1])
        self.assertEqual(q['reduction'],.5)
        self.assertEqual(q['exact_mcnemar_p'],.5)
        self.assertEqual(rules.exposure(cases,'b','a')['reduction'],-.5)

    def test_live_baseline_checks_v119(self):
        for mode in ('v120','nospin','full'):
            s = intervention(mode)
            data = dict(cases=[dict(split='low',case=0,**{mode:dict(searches=[s])})])
            u = dict(radius_deg=12.,tail_prob=.13,radius_reference_deg=12.,tail_reference_prob=.13)
            forecasts = [dict(split='low',case=0,windows=[dict(push=2,steps=[u])])]
            self.assertEqual(rules.compare_live(data,mode,forecasts),1)
            u['radius_deg' if mode=='full' else 'radius_reference_deg'] += .001
            with self.assertRaises(ValueError):
                rules.compare_live(data,mode,forecasts)
