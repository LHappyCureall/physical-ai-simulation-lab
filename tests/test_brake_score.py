"""V144 brake decisions, whole-episode outcomes and fixed-menu recovery checks."""
from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np

from focus_lab.score_trace import load
from phase_lab import robot as previous
from pose_lab.audit import read

from brake_lab import robot, score_checks as audit, score_protocol as p, score_report, stop


def sample(*, enabled=True, side=0.):
    """An alarm before the push ends, followed by one occluded lift sample."""
    events, frames = [], []
    held = 0.
    for local, d, alarm, visible in [(20,10.,False,2),(50,19.5,True,2),(110,19.5,False,0)]:
        peak = 21.
        if enabled and alarm:
            held = stop.choose(peak,held)
        cut = min(held,(100.-side**2)**.5)
        events.append(dict(tick=local,visible=visible,alarm=alarm,latched=bool(held),
                           drift_mm=d,forecast_mm=peak,trim_mm=cut))
        frames.append(dict(tick=600+local,stroke=1,local=local,lift=local>=100,
                           radial_mm=[d,0.] if visible else [None,None],neighbor_poses=visible,
                           trim_mm=cut,physical_mm=d,side_mm=0.,prior_along_mm=0.,prior_side_mm=side,
                           correction_mm=float(np.hypot(side,cut))))
    command = [.1,.2,.3,.2,100./240.]
    return dict(actions=[command,command],events=[[],events],servo=frames,
                seen_start_mm=[[0.,0.],[0.,0.]],strokes=[{},dict(push_start=600,peak_mm=21.)],
                recovery=[None,dict(trigger=False,active=False,changed=False),
                          dict(trigger=enabled,active=enabled,changed=False)],
                first_breach_tick=680,success=False,peak_mm=21.,planning_ms=[1.,2.,3.],searches=[])


class TestEventStream(unittest.TestCase):
    def test_all_discrete_trim_options(self):
        pairs = [(float(peak),last) for peak in np.linspace(0.,45.,100) for last in (0.,3.,6.,8.,10.)]
        for peak,last in pairs:
            self.assertEqual(audit.requested_limit(peak,last),stop.choose(peak,last))

    def test_retain_the_latch_during_lift(self):
        row = sample()
        audit.validate_events(row,'full')
        q = p.brake_metrics([row])
        self.assertEqual((q['samples'],q['alarms'],q['trimmed_frames']),(3,1,2))
        self.assertEqual((q['active'],q['executed'],q['before_crossing']),(1,0,1))
        self.assertEqual(p.brake_events(row)[0]['lead_ticks'],30)
        row['events'][1][-1]['latched'] = False
        with self.assertRaisesRegex(ValueError,'latch'):
            audit.validate_events(row,'full')

    def test_applied_cut_respects_lateral_room(self):
        row = sample(side=9.9)
        audit.validate_events(row,'full')
        row['servo'][-1]['trim_mm'] += .1
        with self.assertRaisesRegex(ValueError,'trim'):
            audit.validate_events(row,'full')

    def test_alarm_without_braking(self):
        row = sample(enabled=False)
        audit.validate_events(row,'nobrake')
        q = p.brake_metrics([row])
        self.assertEqual((q['alarms'],q['trimmed_strokes'],q['no_trim_breaches']),(1,0,1))
        with self.assertRaisesRegex(ValueError,'latch'):
            audit.validate_events(row,'full')

    def test_recovery_counts_only_distinct_surviving_first_actions(self):
        row = sample()
        self.assertEqual(p.brake_metrics([row])['no_choice'],1)
        issued = dict(first=[.1,.2,.3,.4,.45],feasible=True)
        other = dict(first=[.1,.2,.3,.41,.45],feasible=True)
        good = dict(blocked=False)
        review = dict(proposed=1, selected=1, rows=[good,good,dict(blocked=True),None])
        row['searches'] = [dict(stroke=2,without_recovery=0,descent128=review,
                                review=[issued,issued,other,dict(other,feasible=False)])]
        self.assertEqual(p.brake_metrics([row])['single_choice'],1)
        self.assertEqual(p.recovery_options(row,2)['shift_mm'],0.)
        review['rows'][2] = good
        row['searches'][0]['without_recovery'] = 2
        self.assertEqual(p.brake_metrics([row])['multiple_choices'],1)
        self.assertAlmostEqual(p.recovery_options(row,2)['shift_mm'],10.)
        self.assertFalse(p.recovery_options(row,2)['proposed_issued'])
        row['actions'].append(issued['first'])
        self.assertTrue(p.recovery_options(row,2)['proposed_issued'])

    def test_norecover_preserves_observed_trigger(self):
        row = sample()
        row['recovery'][-1]['active'] = False
        audit.validate_events(row,'norecover')
        with self.assertRaisesRegex(ValueError,'recovery'):
            audit.validate_events(row,'full')
        row['recovery'][-1]['trigger'] = False
        with self.assertRaisesRegex(ValueError,'recovery'):
            audit.validate_events(row,'norecover')

    def test_disallow_orphan_and_noncausal_frames(self):
        for key,val in [('local',50),('tick',709),('neighbor_poses',2),('side_mm',1.)]:
            row = sample()
            row['servo'][-1][key] = val
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.validate_events(row,'full')
        row = sample()
        row['events'][1].pop()
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            audit.validate_events(row,'full')

    def test_first_effective_trim_must_precede_a_violation(self):
        row = sample()
        row['first_breach_tick'] = 650
        q = p.brake_metrics([row])
        self.assertEqual((q['before_crossing'], q['at_or_after_crossing']), (0,1))

    def test_same_nominal_endpoint_is_not_a_second_contact(self):
        a,b = sample(),sample()
        b['actions'][-1] = b['actions'][-1].copy()
        b['actions'][-1][-1] += .01
        self.assertIsNone(p.first_change(a,b))


class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archived = read(previous.ROOT/'scores/paired.json')['cases'][34]['full']

    def test_archived_v140(self):
        row = deepcopy(self.archived)
        z,_ = load(previous.ROOT/'paired/high/full-007',('high',7,'full'))
        row.update(events=[[] for _ in row['actions']],recovery=[None]*len(row['planning_ms']),
                   seen_start_mm=(1000.*np.linalg.norm(z['observed'][:-1,1:,:2]-
                                  z['observed'][0,1:,:2],axis=2)).tolist())
        for f in row['servo']:
            k = f['stroke']
            t = f['tick']
            f.update(local=t-row['strokes'][k]['push_start'],side_mm=0.,trim_mm=0.,
                     physical_mm=float(1000.*np.linalg.norm(z['state'][t,1:,:2].astype(float)-
                                       z['state'][0,1:,:2],axis=1).max()))
        for s in row['searches']:
            p.decisions(s)
        p.validate_trial(row,'v140')
        a = score_report.fields(row)
        self.assertEqual(a['failure'],'pass')
        self.assertIsNone(a['push2_brake_alarms'])
        self.assertEqual(p.phase_metrics([row])['rl_changes'],0)

    def test_recovery_charge_and_prior(self):
        base = self.archived['searches'][0]
        i = base['descent128']['selected']
        q,r = deepcopy(base['review'][i]),deepcopy(base['descent128']['rows'][i])
        audit.check_price(q,r,'v140',None,1)
        rl = r['rl']
        target = q['body']==0
        rl.update(prior=dict(rl),expected=.1,cvar=-.2,fork=target,target=target,preference=0.)
        phi = r['phase']
        fee = min(.018,.00085*max(0.,phi['peak_mm']-12.)+.040*phi['breach'])
        r.update(recover_m=fee,total_m=r['total_m']+fee,fee_m=r['fee_m']+fee)
        q['cost_m'] += fee
        audit.check_price(q,r,'full',dict(active=True),1)
        with self.assertRaisesRegex(ValueError,'recovery'):
            audit.check_price(q,r,'full',dict(active=False),1)
        with self.assertRaisesRegex(ValueError,'V140'):
            audit.check_price(q,r,'v140',None,1)

    def test_ablation_keeps_v138_charge(self):
        s = self.archived['searches'][0]
        idx = next(i for i,q in enumerate(s['review']) if q['body']==0 and q['feasible'])
        q,r = deepcopy(s['review'][idx]), deepcopy(s['descent128']['rows'][idx])
        old = r['rl']
        shift = 1. if r['rl_m'] >= 0. else -1.
        r.update(recover_m=0.,rl=dict(gain=shift,dual=old['dual'],prob=0.,prior=old,expected=.1,
                                      cvar=-.3,target=True,fork=True,preference=.08))
        audit.check_price(q,r,'norl',dict(active=False),1)
        with self.assertRaisesRegex(ValueError,'fee'):
            audit.check_price(q,r,'full',dict(active=False),1)

    def test_fixed_repricing_removes_only_increment(self):
        s = dict(gain=.4,dual=.8,prob=.25)
        row = dict(sweep_block=False,tip_block=False,risk_block=False,blocked=False,
                   total_m=.010,rl=dict(s,prior=s),rl_m=audit.price(s),recover_m=.0005)
        other = dict(row,total_m=.011,recover_m=.004,rl_m=.001)
        self.assertEqual(audit.pick([row,other],'rl'),1)
        self.assertEqual(audit.pick([row,other],'recover'),1)
        other['blocked'] = other['risk_block'] = True
        self.assertEqual(audit.pick([row,other],'rl'),0)
        self.assertEqual(audit.pick([row,other],'recover'),0)

    def test_study_design_and_replay(self):
        from brake_lab.score_replay import jobs_for
        for block,n,m in [('gate',12,2),('paired',108,2),('ablate',12,5)]:
            families,modes,generate = p.verify_schedule(robot,block)
            self.assertEqual(sum(len(generate(f)) for f in families),n)
            self.assertEqual(len(modes),m)
        self.assertEqual(sum(len(m)*len(list(g)) for _,_,_,m,g in jobs_for(Path('unused'))),276)

    def test_online_models_follow_controller(self):
        identity = dict(split='high',case=2)
        step = dict(radius_reference_deg=25.,tail_reference_prob=.1,radius_deg=15.,tail_prob=.3)
        windows = [dict(identity,windows=[dict(push=3,steps=[step])])]
        for m in ('v140',*p.CONTROLS):
            prior = m in ('v140','nospin')
            angular = dict(radius_deg=25. if prior else 15., tail_prob=.1 if prior else .3)
            row = dict(searches=[dict(angular=angular,queue_length=1,stroke=2)])
            study = dict(cases=[dict(identity,**{m:row})])
            self.assertEqual(p.compare_live(study,m,windows),1)
            angular['radius_deg'] += .1
            with self.assertRaisesRegex(ValueError,'angular'):
                p.compare_live(study,m,windows)
