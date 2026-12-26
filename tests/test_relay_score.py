"""V92 replay design, counterfactual ranking and consequence attribution."""
from copy import deepcopy
from pathlib import Path
import unittest

from relay_lab import robot, score, score_replay
from relay_lab.score_protocol import (CONTROLS, FALLBACK, FAMILIES, INTERVENTIONS, TEST,
    changes, fallback, intervention, interventions, roster, second_scores, sensitivity,
    stability, targets, verify_cases, verify_schedule, winners)


def command(y=0.):
    return [.4,y,.47,y,.4]


def search():
    pool = [dict(first=command(.01*i),feasible=i>0,body=int(i==3),
                 costs=dict.fromkeys(INTERVENTIONS,float(i))) for i in range(4)]
    pool[2]['first'] = command(.01)
    pool[2]['costs']['noworld'] = .25
    pool[3]['costs'].update(base=.5,norisk=.5)
    return dict(stroke=1,review=pool,issued=command(.01),queue_length=2,verified=4,allowed=3,
                body=0,selected_index=1,prior_index=3)


class Schedule(unittest.TestCase):
    def test_registry_and_replay(self):
        checked = robot.independence()
        self.assertEqual((checked['v92_gate'],checked['v92']),(12,120))
        self.assertEqual(verify_schedule(robot,'ablate')[1],CONTROLS)
        self.assertEqual(tuple(TEST),('paired','ablate'))
        jobs = score_replay.jobs(Path('.'))
        self.assertEqual({(b,s):len(m)*len(list(rows)) for _,b,s,m,rows in jobs},
                         {(b,s):n for b,n in [('paired',54),('ablate',18)] for s in FAMILIES})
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
        base = dict(trials=108,successes=66,breaches=9,
                    all_calls=dict(decisions=400,p95_ms=100.,p95_under_100_ms=False))
        self.assertFalse(targets(base,base)['exceeds_66_of_108'])
        test = targets(dict(base,successes=67,breaches=10),base)
        self.assertTrue(test['beats_paired_baseline'] and test['exceeds_66_of_108'])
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
        self.assertTrue(effects['norisk']['command'] and effects['norisk']['body'])
        self.assertNotIn('norescue',effects)
        s['review'][3]['costs']['norisk'] = 1.
        self.assertFalse(changes(s)['norisk']['command'])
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
        f = dict(commands=[command()],feasible=True,body=0,base_cost_m=.03,cost_m=.031)
        fees = dict(total_m=.031,handoff_m=.001,learn_m=0.,risk_m=0.,world_m=0.,
                    contact=.2,breach=.15,drift_mm=6.)
        relay = dict(mode='full',prior=0,rescued=False,rows=[fees])
        h = dict(finalists=[f],levels=[dict(proposed=1)],selected=0,relay=relay)
        plan = dict(horizon=h,commands=f['commands'])
        score.review(s.copy(),plan,'full')
        relay['mode'] = 'nohandoff'
        with self.assertRaises(ValueError):
            score.review(s.copy(),plan,'nohandoff')
        relay['mode'] = 'full'
        with self.assertRaises(ValueError):
            score.review(dict(s,stroke=1),plan,'full')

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
        b['fallback'].append(dict(push=2,issued=True))
        self.assertEqual(interventions([c])['same_push']['gained'],1)


class Consequences(unittest.TestCase):
    @staticmethod
    def row(peak,prob,contact,prior=False):
        label = dict(breach=peak>20.,prior_breach=prior,peak_mm=peak,first_breach=peak>20. and not prior,
                     contact=contact,peak_impulse_Ns=.02 if contact else 1.e-7)
        q = dict(contact=.7,breach=prob,v85=.1,drift_mm=14.,actual=label)
        return dict(second=q,second_probability=prob,strokes=[{},dict(peak_mm=peak)],
                    searches=[dict(stroke=1,measured_peak_mm=peak)])

    def test_contact_breach_and_prior_breach(self):
        rows = [self.row(20.,.2,True),self.row(21.,.19,True),self.row(25.,.3,False,True)]
        q = second_scores(rows+[dict(strokes=[{}],second=None,second_probability=None)])
        self.assertEqual((q['n'],q['contacts'],q['contact_only']),(3,2,1))
        self.assertEqual((q['breaches'],q['caught'],q['missed'],q['first_breaches']),(2,1,1,1))
        self.assertAlmostEqual(q['prior_brier'],(.1**2+.9**2*2)/3)
        for field,value in [('v85',1.2),('contact',-.1),('drift_mm',70.)]:
            bad = deepcopy(rows)
            bad[1]['second'][field] = value
            with self.assertRaises(ValueError):
                second_scores(bad)

    def test_retry_counts_one_planner_call(self):
        attempt = dict(push=2,issued=True,reason=FALLBACK[0],ms=100.,initial_ticks=120)
        first = dict(strokes=[{},{}],planning_ms=[1.,100.],fallback=[attempt],success=True,peak_mm=18.)
        stop = dict(first,strokes=[{}],fallback=[dict(attempt,issued=False)],success=False,peak_mm=21.)
        self.assertEqual(fallback([first,stop]),dict(layouts=2,attempts=2,issued=1,initial_ticks=240,
                                                    over_budget=2,passed=1,breached=1))
        with self.assertRaises(ValueError):
            fallback([dict(first,fallback=[attempt,attempt])])
        with self.assertRaises(ValueError):
            fallback([dict(first,planning_ms=[1.,99.])])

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
