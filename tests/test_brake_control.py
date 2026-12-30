import unittest
from brake_lab import criteria, robot


class Release(unittest.TestCase):
    @staticmethod
    def panel(n,w):
        item = dict(layouts=n,breaches=1,successes=w,p95_ms=78.)
        return dict(v140=dict(item,successes=w-1),full=item)

    def test_strict_thresholds_and_fallback(self):
        gate = self.panel(12,7)
        def pick(panel,retained=True,n=30,upper=9.999):
            return criteria.review(gate,panel,retained,n,upper)['default']
        panel = self.panel(108,82)
        self.assertEqual(pick(panel),'full')
        self.assertEqual(pick(self.panel(108,81)),'v46')
        self.assertEqual(pick(panel,False),'v46')
        self.assertEqual(pick(panel,n=29),'v46')
        self.assertEqual(pick(panel,upper=10.),'v46')
        panel['full']['p95_ms'] = 80.
        self.assertEqual(pick(panel),'v46')
        panel['full'].update(p95_ms=75.,breaches=2)
        self.assertEqual(pick(panel),'v46')

    def test_population(self):
        for b,n in [('gate',3),('paired',27),('ablate',3)]:
            order,groups,make = robot.protocol(b)
            self.assertEqual(order,robot.CONTROLS if b=='ablate' else robot.PAIR)
            self.assertTrue(all(len(make(s))==n for s in groups))

    def test_horizon_only_stops_for_high_confidence_finish(self):
        from phase_lab.fast import finish
        f = dict(commands=[1,2],feasible=True,path=[[[.1,0.]]],peak_mm=14.,predicted_hit_mass=.8)
        self.assertTrue(finish(f,[.102,0.]))
        for k,v in [('commands',[1]),('feasible',False),('peak_mm',15.01),('predicted_hit_mass',.59)]:
            self.assertFalse(finish(dict(f,**{k:v}),[.102,0.]))
        self.assertFalse(finish(f,[.11,0.]))

    def test_no_override_of_original_vetoes(self):
        from brake_lab.planner import charge
        angular = dict(tilt_prob=[[0.,0.,0.]],prob=.1,spread_deg=3.)
        rl = dict(gain=.92,dual=1.,prob=.1)
        rl['prior'] = dict(gain=-.1,dual=.9,prob=.05)
        def score(gap,mode='full',p=.3,active=False):
            return charge([gap]*3,angular,dict(breach=p,peak_mm=18.),rl,mode,active)
        self.assertTrue(score(.8,'nobrake')['blocked'])
        self.assertTrue(score(8.,p=.7)['blocked'])
        self.assertTrue(score(8.,'norecover',.7)['blocked'])
        self.assertAlmostEqual(score(8.,'norl')['rl_m'],.00145)
        self.assertEqual(score(8.)['rl_m'],-.006)
        self.assertEqual(score(8.)['recover_m'],0.)
        self.assertAlmostEqual(score(8.,active=True)['recover_m'],.0171)
        self.assertAlmostEqual(score(8.,p=.9,active=True)['recover_m'],.018)
        with self.assertRaises(ValueError):
            score(8.,p=float('nan'))

    def test_recovery_latch_in_stop_plans(self):
        from unittest.mock import patch
        from brake_lab import planner
        for mode in ('norecover','full'):
            for latched in (False,True):
                with patch.object(planner.fast,'plan',return_value=dict(commands=[])):
                    r = planner.plan(None,None,3,None,None,mode,[1,2],last_event=dict(latched=latched))
                    self.assertEqual(r['recovery'],dict(trigger=latched,active=latched and mode=='full',
                                                       changed=False))
