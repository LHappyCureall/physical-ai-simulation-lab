"""V140 phase scoring, inherited safety checks and independent review exports."""
from copy import deepcopy
import unittest
from pathlib import Path

from focus_lab.score_trace import load
from pose_lab.audit import read
from pivot_lab import robot as previous

from phase_lab import robot, score
from phase_lab import score_checks as audit
from phase_lab import score_protocol as p
from phase_lab import score_report


def priced(prob=.5, peak=18., *, mode='full', gain=.2):
    # Construct one viable legacy candidate with a 3 mm approach gap.
    fee = .00060 + .009*.20 + .020*.10 + .002*.30 + .00002*10.
    r = dict(gap_mm=[3.,4.,5.], mass=[.2,.3,.5], radius=17., spread_deg=10., prob=.3,
             tilt_prob=[[.4,.2,.1]]*3, p15=.2, p45=.1, sweep_block=False, tip_block=False,
             edge_m=.00060, tip_m=.0038, angular_m=.0008, blocked=False)
    if mode != 'v136':
        d = dict(approach_mm=0., push_mm=17., lift_mm=peak, settle_mm=10., peak_mm=peak,
                 breach=prob, breach_raw=.48, spread_mm=1., xy_mm=[[[400.,10.]]*3]*5)
        r.update(phase=d, rl=dict(gain=gain, dual=.4, prob=.25),
                 risk_m=0. if mode=='norisk' else min(.020,.018*prob+.0005*max(0.,peak-15.)),
                 rl_m=0. if mode=='norl' else min(.010,max(-.006,.001-.010*gain)),
                 risk_block=mode!='norisk' and prob>=.70)
        fee += r['risk_m'] + r['rl_m']
        r['blocked'] = r['risk_block']
    r.update(fee_m=fee, total_m=.11+.001+fee)
    return dict(prior_m=.11,learn_m=.001,cost_m=r['total_m']), r


class TestPricing(unittest.TestCase):
    def test_caps_and_risk_boundary(self):
        for mode in ('v136', *p.CONTROLS):
            for prob,peak,gain in ((.69999,18.,.2),(.70,26.,1.),(.95,65.,-1.)):
                with self.subTest(mode=mode,prob=prob):
                    q,r = priced(prob,peak,mode=mode,gain=gain)
                    audit.check_price(q,r,mode)

    def test_detects_tampered_fee_and_legacy_veto(self):
        q,r = priced()
        for field,v in [('risk_m',0.),('rl_m',0.),('fee_m',.019),('edge_m',.004),
                        ('sweep_block',True),('risk_block',True),('blocked',True),('total_m',0.)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check_price(q,dict(r, **{field:v}),'full')

    def test_norisk_still_requires_the_other_checks(self):
        q,r = priced(.79,mode='norisk')
        audit.check_price(q,r,'norisk')
        with self.assertRaises(ValueError):
            audit.check_price(q,r,'full')
        with self.assertRaises(ValueError):
            audit.check_price(q,dict(r, gap_mm=[.9,2.,3.]),'norisk')
        with self.assertRaises(ValueError):
            audit.check_price(q,r,'v136')

    def test_invalid_forecast(self):
        q,r = priced()
        for k,v in [('xy_mm',[]),('lift_mm',-1.),('spread_mm',-1.),('peak_mm',17.),('breach',float('nan')),('breach_raw',2.)]:
            with self.subTest(field=k), self.assertRaises(ValueError):
                audit.check_price(q,dict(r,phase=dict(r['phase'], **{k:v})),'full')
        with self.assertRaises(ValueError):
            audit.check_price(q,dict(r,rl=dict(r['rl'],dual=-1.)),'full')

    def test_counterfactual_retains_other_vetoes(self):
        a,b = priced(.80)[1], priced(.20)[1]
        a['total_m'] = .12
        rows = [None,a,b]
        self.assertEqual(audit.pick(rows,'risk'),1)
        self.assertEqual(audit.pick(rows,'rl'),2)
        a['sweep_block'] = True
        self.assertEqual(audit.pick(rows,'risk'),2)
        b['tip_block'] = True
        self.assertIsNone(audit.pick(rows,'risk'))

    def test_cost_change_with_same_first_contact(self):
        s = dict(stroke=2,depth=2,descent128=dict(rows=[priced()[1]]*2,selected=None,proposed=1),
                 review=[dict(body=0,first=[0.,0.,.1,0.,.5])]*2,without_rl=0,without_risk=1)
        q = p.phase_metrics([dict(searches=[s],crossing=None)])
        self.assertEqual(q['rl_changes'],1)
        self.assertEqual(q['rl_contacts'],0)
        self.assertEqual(q['selected'],0)
        self.assertIsNone(q['brier'])

    def test_predicted_breach_uses_selected_candidate(self):
        d = dict(rows=[priced(.8)[1],priced(.2)[1]],selected=1,proposed=1)
        s = dict(stroke=1,depth=1,descent128=d,review=[dict(body=0,first=[.1])]*2,without_rl=1,without_risk=1)
        stroke = dict(phase_actual=dict(approach=1.,push=21.,lift=19.,settle=10.),peak_mm=21.,
                      centers_mm=[[[401.,10.]]*3]*5)
        q = p.phase_metrics([dict(searches=[s],crossing=dict(push=2),strokes=[{},stroke])])
        self.assertEqual((q['selected'],q['observed'],q['push_mae_mm'],q['peak_mae_mm']),(1,1,4.,3.))
        self.assertAlmostEqual(q['brier'],.64)
        self.assertEqual(q['neighbor_xy_mm'], [1.]*5)

    def test_study_design(self):
        for block,n,m in [('gate',12,2),('paired',108,2),('ablate',12,5)]:
            families,modes,generate = p.verify_schedule(robot,block)
            self.assertEqual(sum(len(generate(f)) for f in families),n)
            self.assertEqual(len(modes),m)
        with self.assertRaisesRegex(ValueError,'layout'):
            p.verify_cases(dict(layouts=108,cases=[]),'paired')

    def test_replay_scope(self):
        from phase_lab.score_replay import jobs_for
        groups = jobs_for(Path('unused'))
        self.assertEqual(len(groups),8)
        self.assertEqual(sum(len(m)*len(list(g)) for _,_,_,m,g in groups),276)
        single, = jobs_for(Path('unused'),'smoke','low',0,'v136')
        self.assertEqual((single[3],len(single[4])),(('v136',),1))
        with self.assertRaisesRegex(ValueError,'roster'):
            jobs_for(previous.ROOT,'paired','low')

    def test_online_models_follow_controller(self):
        identity = dict(split='high',case=2)
        step = dict(radius_reference_deg=25.,tail_reference_prob=.1,radius_deg=15.,tail_prob=.3)
        windows = [dict(identity,windows=[dict(push=3,steps=[step])])]
        for m in ('v136',*p.CONTROLS):
            prior = m in ('v136','nospin')
            angular = dict(radius_deg=25. if prior else 15., tail_prob=.1 if prior else .3)
            row = dict(searches=[dict(angular=angular,queue_length=1,stroke=2)])
            study = dict(cases=[dict(identity,**{m:row})])
            self.assertEqual(p.compare_live(study,m,windows),1)
            angular['radius_deg'] += .1
            with self.assertRaisesRegex(ValueError,'angular'):
                p.compare_live(study,m,windows)


class TestRecordedTrial(unittest.TestCase):
    """On V136 High 023 Franka reached the goal but displaced a neighbor on push four."""
    @classmethod
    def setUpClass(cls):
        z,_ = load(previous.ROOT/'paired/high/full-023', ('high',23,'full'))
        cls.row = next(c['full'] for c in read(previous.ROOT/'scores/paired.json')['cases']
                       if c['split']=='high' and c['case']==23)
        score.annotate(z,cls.row)
        for s in cls.row['searches']:
            p.decisions(s)

    def test_actual_stage_peaks_and_csv(self):
        p.validate_trial(self.row,'v136')
        f = score_report.fields(self.row)
        self.assertEqual(f['failure'],'drift')
        self.assertEqual(f['first_breach_push'],4)
        self.assertAlmostEqual(f['push4_push_actual_mm'],23.37,places=2)
        self.assertAlmostEqual(f['push4_peak_mm'],23.43,places=2)
        self.assertIsNone(f['push4_breach_probability'])
        self.assertEqual(p.phase_metrics([self.row])['first_breaches'],[0,0,0,1,0])

    def test_wrong_phase_peak_or_event(self):
        for field in ('peak','event'):
            row = deepcopy(self.row)
            s = row['strokes'][3]
            if field=='peak':
                s['phase_actual']['lift'] += 100.
            else:
                s['phase_event'] = None
            with self.assertRaisesRegex(ValueError,'peak|Peak'):
                p.validate_trial(row,'v136')

    def test_shifted_event_and_sample_grid(self):
        for key, value in [('phase_event','lift'),('phase_ticks',[2,1,0]),('centers_mm',[])]:
            row = deepcopy(self.row)
            row['strokes'][3][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.validate_trial(row,'v136')

    def test_legacy_trace_forbids_new_charges(self):
        with self.assertRaisesRegex(ValueError,'phase decision'):
            p.validate_trial(self.row,'full')

    def test_corrupt_steering_or_camera(self):
        row = deepcopy(self.row)
        row['servo'][0]['fine_left_mm'] = .25
        with self.assertRaisesRegex(ValueError,'adaptive'):
            p.validate_trial(row,'v136')
        row = deepcopy(self.row)
        row['preflight'][0]['requested'] = not row['preflight'][0]['requested']
        with self.assertRaisesRegex(ValueError,'camera'):
            p.validate_trial(row,'v136')
