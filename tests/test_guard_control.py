"""Closed-loop intervention, matching, and promotion invariants for V124."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from guard_lab import branches,checkpoint,criteria,planner,robot,servo


def pose(mm):
    x = np.zeros((3,7))
    x[:,6] = 1.
    x[1,0] = mm*.001
    return x


class TestGuard(TestCase):
    def test_restore_includes_all_earlier_drift(self):
        def trial(n):
            return dict(actions=np.zeros((n,5)),observed=np.zeros((n+1,3,7)),goal=np.zeros(2),
                        state=np.zeros((n*2+1,3,13)),ticks=np.arange(0,n*2+1,2))
        for prefix in (1,2):
            src,after = trial(5),trial(5-prefix)
            src['state'][1,1,1] = .021
            log,data = checkpoint.stitch(dict(actions=[1]*(5-prefix),plans=[{}]*(5-prefix),prefix=prefix),after,
                                        dict(actions=[0]*5,plans=[{}]*5),src)
            self.assertEqual(log['actions'],[0]*prefix+[1]*(5-prefix))
            self.assertEqual(data['state'][:,1,1].max(),.021)
            np.testing.assert_array_equal(data['ticks'],np.arange(0,11,2))

    def test_contrast_requires_real_change_and_verified_move(self):
        def candidate(x,safe=True):
            return dict(commands=[[x,0.,0.,.04,.5]],feasible=safe,cost_m=0.,
                        peak_mm=18.,path=[pose(0.)])
        pool = [candidate(0.),candidate(.025,False),candidate(.003)]
        plan = dict(horizon=dict(selected=0,finalists=pool),commands=pool[0]['commands'])
        self.assertIsNone(branches.contrast(plan))
        pool.append(candidate(.017))
        self.assertEqual(branches.contrast(plan)[1],3)

    def test_servo_requires_visible_consecutive_frames(self):
        cmd = np.array([.45,.2,.5,.2,.4])
        def request(s,observation):
            return s.feedback(observation,pose(0),pose(0),np.array([.5,.2]),cmd,pose(0),32,np.zeros(2))
        s = servo.ApproachGuard(True)
        np.testing.assert_array_equal(request(s,pose(11.)),np.zeros(2))
        v = request(s,pose(13.))
        self.assertLess(v[0],0.)
        self.assertEqual(v[1],0.)
        hidden = pose(0.)
        hidden[1] = np.nan
        s = servo.ApproachGuard(True)
        request(s,hidden)
        base = servo.Guard(True,True)
        request(base,hidden)
        np.testing.assert_array_equal(request(s,pose(13.)),request(base,pose(13.)))

    def test_alarm_controls_rate_but_preserves_reference(self):
        plan = dict(commands=[[1]],horizon=dict(selected=0,reserve=dict(active=False),
                    finalists=[dict(body=0,raw_peaks_mm=[[3.]],finish120=dict(tip=.01),
                                    early124=dict(alarm=True))]))
        for m in ('v120','noearly'):
            self.assertEqual(servo.frequency(servo.select(m,1,plan)),15.)
        self.assertEqual(servo.frequency(servo.select('full',1,plan)),30.)
        self.assertEqual(servo.frequency(servo.select('full',3,plan)),15.)

    def test_legacy_reach_expansion_not_disabled_in_control(self):
        result = dict(commands=[],reason='complete')
        model = (None,None,dict(engine=type('Engine',(),{})(),transfer={},specialist={}))
        with patch.object(planner.base,'decide',return_value=result) as call:
            planner.plan(None,None,4,model,None,'noearly',[(None,)*4])
            self.assertEqual(call.call_args.args[5],'full')
            self.assertEqual(call.call_args.kwargs['factory'].__name__,'factory')

    def test_baseline_delegates_to_v120(self):
        with patch.object(planner.original,'plan',return_value=42) as old:
            self.assertEqual(planner.plan(1,2,3,4,5,'v120',[]),42)
            old.assert_called_once_with(1,2,3,4,5,'full',[])

    def test_hold_when_new_policy_adds_breaches(self):
        def panel(n,a,b):
            return {k:dict(layouts=n,successes=v,breaches=1,p95_ms=67.)
                    for k,v in [('v120',a),('full',b)]}
        gate,test = panel(12,7,8),panel(108,75,82)
        self.assertEqual(criteria.review(gate,test,True,30,9.)['default'],'full')
        test['full']['breaches'] = 2
        self.assertEqual(criteria.review(gate,test,True,30,9.)['default'],'v46')
        self.assertEqual(robot.protocol('deploy')[0],('v46','full'))
