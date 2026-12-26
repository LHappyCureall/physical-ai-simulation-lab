"""V89 conditional probabilities, decision safety, and policy vetoes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from relay_lab import criteria, planner, promotion, risk, robot


class Relay(TestCase):
    def test_mixture(self):
        w = np.zeros((27,5))
        w[0] = [np.log(3.),-np.log(3.),4.,np.log(3.),20.]
        test = np.ones((3,17))
        result = risk.estimate(w,test)
        np.testing.assert_allclose(result,np.tile([.75,.625,16.],(3,1)))
        self.assertTrue(np.isfinite(risk.estimate(w*1000,test)).all())

    def test_fold_boundaries(self):
        counts = robot.independence()
        self.assertEqual(counts['v92'],120)
        self.assertEqual(counts['v92_gate'],12)

    def test_policy_veto(self):
        def stats(n,k,b=1,ms=87.):
            return dict(layouts=n,successes=k,breaches=b,p95_ms=ms)
        gate = dict(v46=stats(12,6),full=stats(12,6))
        def select(full,upper=9.,n=30,keep=True):
            return criteria.review(gate,dict(v46=stats(108,66),full=full),keep,n,upper)['default']
        self.assertEqual(select(stats(108,67)),'full')
        for args in [(stats(108,66),),(stats(108,70,2),),(stats(108,67,1,100.),),
                     (stats(108,70),10.),(stats(108,70),9.,29),(stats(108,70),9.,31,False)]:
            self.assertEqual(select(*args),'v46')
        with TemporaryDirectory() as d, patch.object(promotion,'decide',return_value={'default':'full'}):
            self.assertEqual(promotion.active(Path(d)),'v46')
            p = Path(d)/'promotion.json'
            p.write_text('{"default":"v46"}')
            self.assertEqual(promotion.active(Path(d)),'v46')
            p.write_text('{"default":"full"}')
            self.assertEqual(promotion.active(Path(d)),'full')

    def test_rescue_is_bounded_and_only_for_failed_contact_searches(self):
        for reason in (*planner.STOPS,'within goal tolerance','observed neighbor beyond drift limit'):
            for mode in ('full','norescue'):
                expected = mode=='full' and reason in planner.STOPS
                with patch.object(planner.base,'decide',side_effect=[
                    dict(reason=reason,commands=[],evaluated=42),dict(reason=reason,commands=[])]) as decide:
                    p = planner.plan(None,None,4,(),None,mode,[1])
                    self.assertEqual(decide.call_count,1+int(expected))
                    self.assertEqual('fallback' in p,expected)
                    if expected:
                        self.assertEqual(p['initial_evaluated'],42)

    def test_hard_veto_and_selected_cache(self):
        s,g,_ = robot.protocol('gate')[2]('low')[0]
        def row(i):
            return dict(body=i%2,commands=[[.4,0.,.48,.02*i,.41]],path=[s.tolist()],
                        feasible=i!=2,cost_m=[.010,.011,-.04][i],sigma_mm=2.,risk=0.,q=0.,peak_mm=12.+5*i)
        pool = [row(i) for i in range(3)]
        data = dict(horizon=dict(finalists=pool,selected=0),estimated_friction=.3,estimated_mass=.2)
        cache = dict(impact=None,endgame=None,moves=0,target_steps=[0,3])
        with patch.object(planner.risk,'predict',return_value=np.zeros((3,3))), patch.object(
                planner.learn,'predict',return_value=np.array([[0.,0.],[-.002,0.],[0.,0.]])):
            planner.revise(data,s,s,g,2,'noworld',cache,.1,(),False)
        self.assertEqual(data['horizon']['selected'],1)
        self.assertEqual(cache['target_steps'],[0])
        self.assertEqual(cache['moves'],1)
        self.assertIsNone(cache['follow'])
        self.assertEqual(data['commands'],pool[1]['commands'])
