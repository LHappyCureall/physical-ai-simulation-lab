"""V96 replay design, counterfactual ranking and consequence attribution."""
from copy import deepcopy
from pathlib import Path
import unittest

from lateral_lab import robot, score, score_replay
from lateral_lab.score_protocol import (CONTROLS, FAMILIES, INTERVENTIONS, TEST,
    changes, intervention, interventions, roster, compare_live, matched_offset, sideways, sensitivity, uncertainty,
    stability, targets, verify_cases, verify_schedule, winners)


def command(y=0.):
    return [.4,y,.47,y,.4]


def search():
    pool = [dict(first=command(.01*i),feasible=i>0,body=int(i==3),
                 costs=dict.fromkeys(INTERVENTIONS,float(i))) for i in range(4)]
    pool[2]['first'] = command(.01)
    pool[2]['costs']['noworld'] = .25
    pool[3]['costs'].update(base=.5,nolateral=.5)
    return dict(stroke=1,review=pool,issued=command(.01),queue_length=2,verified=4,allowed=3,
                body=0,fees=dict(side=False),selected_index=1,prior_index=3)


class Schedule(unittest.TestCase):
    def test_registry_and_replay(self):
        checked = robot.independence()
        self.assertEqual((checked['v96_gate'],checked['v96']),(12,120))
        self.assertEqual(verify_schedule(robot,'ablate')[1],CONTROLS)
        self.assertEqual(tuple(TEST),('paired','ablate'))
        jobs = score_replay.jobs(Path('.'))
        self.assertEqual({(b,s):len(m)*len(list(rows)) for _,b,s,m,rows in jobs},
                         {(b,s):n for b,n in [('paired',54),('ablate',15)] for s in FAMILIES})
        with self.assertRaises(ValueError):
            score_replay.replay(Path('.'),block='paired',publish=True)
        with self.assertRaises(ValueError):
            list(score_replay.jobs(Path('.'),'ablate','east',0,'v46'))

    def test_complete_pairs_only(self):
        items = [dict(block='paired',split=s,case=i,v46={},full={}) for s,i in roster('paired')]
        panel = dict(layouts=108,cases=items)
        verify_cases(panel,'paired')
        items[-1]['extra'] = {}
        with self.assertRaises(ValueError):
            verify_cases(panel,'paired')
        items[-1] = items[-2]
        with self.assertRaises(ValueError):
            verify_cases(panel,'paired')

    def test_targets_use_matched_n(self):
        base = dict(trials=108,successes=75,breaches=9,
                    all_calls=dict(decisions=400,p95_ms=100.,p95_under_100_ms=False))
        self.assertFalse(targets(base,base)['over_70_percent'])
        test = targets(dict(base,successes=76,breaches=10),base)
        self.assertTrue(test['beats_paired_baseline'] and test['over_70_percent'])
        self.assertFalse(test['no_more_breaches'] or test['all_calls_p95_under_100_ms'])
        with self.assertRaises(ValueError):
            targets(dict(base,trials=107),base)


class Reranking(unittest.TestCase):
    def test_veto_and_duplicate_commands(self):
        s = search()
        self.assertEqual(winners(s['review'])['full'],1)
        effects = changes(s)
        self.assertTrue(effects['noworld']['queue'])
        self.assertFalse(effects['noworld']['command'])
        self.assertTrue(effects['nolateral']['command'] and effects['nolateral']['body'])
        self.assertNotIn('noside',effects)
        s['review'][3]['costs']['nolateral'] = 1.
        self.assertFalse(changes(s)['nolateral']['command'])
        r = dict(searches=[s,dict(s,stroke=2)])
        self.assertEqual(sensitivity([r])['changed']['base']['commands'],2)
        self.assertEqual(sensitivity([r],2)['changed']['base']['layouts'],1)

    def test_reject_bad_record(self):
        for k,v in [('issued',command(.1)),('selected_index',2),('prior_index',2),('verified',3),('body',1)]:
            with self.assertRaises(ValueError):
                changes(dict(search(),**{k:v}))
        q = search()
        q['review'][0]['costs']['base'] = float('nan')
        with self.assertRaises(ValueError):
            changes(q)

    def test_policy_specific_fees(self):
        s = dict(stroke=3,verified=1,allowed=1,body=0,queue_length=1)
        f = dict(commands=[command()],feasible=True,body=0,base_cost_m=.03,cost_m=.03,side=True)
        fees = dict(total_m=.03,lateral_m=0.,learn_m=0.,world_m=0.,side=True,
                    lateral_mm=7.,return_value=.5,radius_deg=None,tail_prob=None)
        rank = dict(mode='full',prior=0,rows=[fees])
        h = dict(finalists=[f],levels=[dict(proposed=2)],selected=0,lateral=rank,side_proposed=1)
        plan = dict(horizon=h,commands=f['commands'])
        score.review(s.copy(),plan,'full')
        with self.assertRaises(ValueError):
            score.review(s.copy(),plan,'noside')
        with self.assertRaises(ValueError):
            score.review(dict(s,stroke=1),plan,'full')
        for field,invalid in [('side',False),('lateral_m',-.005),('world_m',.01),
                              ('tail_prob',.25),('lateral_mm',-5.),('return_value',float('inf'))]:
            wrong = deepcopy(plan)
            wrong['horizon']['lateral']['rows'][0][field] = invalid
            with self.assertRaises(ValueError):
                score.review(s.copy(),wrong,'full')

    def test_rejected_pool_preserves_provenance(self):
        s = dict(stroke=2,verified=1,allowed=0,queue_length=0)
        f = dict(commands=[command()],feasible=False,body=0,cost_m=.03,side=True)
        h = dict(finalists=[f],levels=[dict(proposed=1)],selected=None,side_proposed=1)
        plan = dict(horizon=h,commands=[])
        score.review(s,plan,'full')
        self.assertTrue(s['review'][0]['side'])
        h['side_proposed'] = 0
        with self.assertRaises(ValueError):
            score.review(s,plan,'full')

    def test_local_override_is_distinct_from_pair_difference(self):
        a = dict(success=False,actions=[command(),command(.03)])
        b = dict(success=True,actions=[command(.0001),command(.01)],searches=[search()],fallback=[])
        c = dict(v46=a,full=b)
        item = intervention(c)
        self.assertEqual((item['first_difference'],item['first_mm_or_tick']),(1,2))
        self.assertEqual(interventions([c])['same_push']['gained'],1)
        b['actions'][0][-1] += 1./240.
        self.assertEqual(intervention(c)['override_timing'],'later')
        a['actions'] = b['actions'][:1]
        b['searches'] = []
        self.assertEqual(intervention(c)['first_mm_or_tick'],2)
        self.assertEqual(interventions([c])['none']['gained'],1)
        q = search()
        q['fees']['side'] = True
        q['review'][3]['costs']['base'] = 3.
        q['prior_index'] = 1
        b['searches'] = [q]
        self.assertEqual(interventions([c])['same_push']['gained'],1)


class Consequences(unittest.TestCase):
    def test_lateral_offset(self):
        strokes = [dict(transverse_mm=x,cumulative_peak_mm=1.) for x in [0.,12.,-4.,-8.,-12.]]
        s = dict(stroke=2,queue_length=1,side_proposed=3,nominal_mm=6.,
                 review=[dict(side=True,feasible=True)],fees=dict(side=True,lateral_mm=4.5))
        r = dict(strokes=strokes,searches=[s],success=False,peak_mm=1.,shortfall_mm=3.)
        breached = dict(r,peak_mm=23.,strokes=[strokes[0],dict(strokes[1],cumulative_peak_mm=23.)],
                        searches=[])
        metrics = sideways([r,breached])
        self.assertEqual(metrics['safe_off_line_after_two'],1)
        self.assertEqual(metrics['mean_reduction_mm'],8.)
        self.assertEqual(metrics['nominal_mae_mm'],2.)
        self.assertEqual(metrics['prediction_mae_mm'],.5)
        self.assertEqual(metrics['miss_lateral_gt10'],[0,1,0,0,1])
        self.assertEqual(metrics['safe_five_misses'],1)
        self.assertIsNone(sideways([breached])['prediction_mae_mm'])

    def test_common_offsets_include_stops(self):
        def row(cross,peak):
            return dict(success=len(cross)>2 and abs(cross[-1])<=10. and peak<=20.,peak_mm=peak,
                        strokes=[dict(transverse_mm=x,cumulative_peak_mm=0.) for x in cross])
        stop = row([1.,11.],8.)
        third = row([1.,-12.,-5.],21.)
        other = row([1.,10.,8.],10.)
        cases = [dict(split='low',case=0,a=stop,b=third),dict(split='low',case=1,a=other,b=third)]
        result = matched_offset(cases,'a','b')
        self.assertEqual(result['keys'],[['low',0]])
        self.assertEqual(result['a']['dispatched_third'],0)
        self.assertEqual(result['a']['by_end_mm'],0.)
        self.assertEqual(result['b']['in_corridor_end'],1)
        self.assertEqual(result['b']['passed'],0)
        self.assertEqual(result['b']['breach'],1)
        ci = score.offset_effect(cases,'a','b',score.indices(cases))
        self.assertEqual(ci['by_third_mm']['ci95'],[7.,7.])
        self.assertLess(ci['valid_draws'],5000)

    def test_coverage_counts_and_event_brier(self):
        near = dict(rotation_after_deg=30.,radius_deg=30.,tail_prob=.2)
        far = dict(rotation_after_deg=31.,radius_deg=25.,tail_prob=.9)
        cases = [dict(windows=[dict(steps=[near,far]),dict(steps=[far])])]
        report = uncertainty(cases)
        self.assertEqual(report['1']['covered'],1)
        self.assertEqual(report['1']['extreme'],1)
        self.assertAlmostEqual(report['1']['tail_brier'],.025)
        self.assertEqual(report['2']['n'],1)
        self.assertIsNone(report['4']['mean_radius_deg'])
        for key,value in [('radius_deg',-1.),('tail_prob',1.1),('rotation_after_deg',float('nan'))]:
            invalid = deepcopy(cases)
            invalid[0]['windows'][0]['steps'][0][key] = value
            with self.assertRaises(ValueError):
                uncertainty(invalid)

    def test_reconstruct_confidence_only_on_shared_command(self):
        fees = dict(tail_prob=.21,radius_deg=11.)
        search = dict(fees=fees,stroke=2,queue_length=2,allowed=2)
        study = dict(cases=[dict(split='low',case=0,full=dict(searches=[search]))])
        steps = [dict(fees),dict(tail_prob=.08,radius_deg=22.)]
        cases = [dict(split='low',case=0,windows=[dict(push=3,steps=steps)])]
        self.assertEqual(compare_live(study,'full',cases),1)
        steps[0]['tail_prob'] = .20
        with self.assertRaises(ValueError):
            compare_live(study,'full',cases)
        fees.update(tail_prob=None,radius_deg=None)
        with self.assertRaises(ValueError):
            compare_live(study,'full',cases)
        search['allowed'] = 1
        self.assertEqual(compare_live(study,'full',cases),0)

    def test_orientation_requires_confidence_and_coverage(self):
        def result(n,upper):
            row = dict(split='low',windows=[dict(steps=[dict(rotation_after_deg=8.)]*4)])
            four = dict(windows=n,rotation_deg=dict(after_ci95=[6.,upper]))
            return stability(dict(cases=[row]*n,all={'4':four}))['stable_under_10_deg']
        self.assertFalse(result(29,9.9))
        self.assertFalse(result(30,10.))
        self.assertTrue(result(30,9.99))
        with self.assertRaises(ValueError):
            result(30,float('nan'))


if __name__=='__main__':
    unittest.main()
