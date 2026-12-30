"""V148. Detect drift in recorded decisions, measurements and control events."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from repeat_lab import replay, robot


class ReplayChecks(TestCase):
    def test_counterbalanced_panel(self):
        modes = robot.CONTROLS
        names = [f'{name}-{k:03d}' for k in range(3) for name in robot.order(modes,'west',k)]
        meta = dict(block='ablate',split='west',modes=list(modes),recordings=names)
        result = replay.roster(meta,'ablate','west')
        self.assertEqual(len(result),3)
        self.assertIn('twin',result[0][1])
        for altered in (names[1:],names[::-1],names[:-1]+[names[0]]):
            with self.assertRaises(ValueError):
                replay.roster(dict(meta,recordings=altered),'ablate','west')

    def test_smoke_never_counts_as_full(self):
        meta = dict(block='smoke',split='low',modes=list(robot.PAIR),
                    recordings=['v144-000','full-000'])
        self.assertEqual(replay.roster(meta,'smoke','low',partial=True),[(0,robot.PAIR)])
        with self.assertRaises(ValueError):
            replay.roster(meta,'smoke','low')

    def test_only_continuous_fields_have_tolerance(self):
        e = dict(early_latched=True,cross_error_mm=None,tick=4,visible=2,side_gain=.13)
        replay.event_match([e],[dict(e,side_gain=.130009)],'sample')
        for bad in ([],[{}],[dict(e,side_gain=.130011)],[dict(e,side_gain=float('nan'))],
                    [dict(e,early_latched=1)],[dict(e,visible=2.)],[dict(e,side_gain=False)],
                    [dict(e,cross_error_mm=.0)],[dict(e,tick=4.000000001)]):
            with self.assertRaises(ValueError):
                replay.event_match([e],bad,'sample')

    def test_twin_executes_full_policy_without_reading_recorded_events(self):
        commands = [[.4,.0,.5,.0,.42],[.45,.0,.51,.0,.45]]
        event = dict(early_latched=True,lateral_mm=.31)
        plans = [dict(commands=[cmd],predicted=[np.zeros((3,7)).tolist()]) for cmd in commands]
        plans.append(dict(commands=[]))
        z = dict(ticks=np.array([0,2,4]),actions=np.array(commands),goal=np.zeros(2),
                 paddle=np.ones((4,3)),phase=np.array([1,2,1,2]),servo_ticks=[3],
                 aux_ticks=[],servo_delta=np.array([[.00031,.0]]))
        log = dict(mode='twin',split='west',case=1,planner_ticks=[0,2,4],
                   plans=[dict(deepcopy(p),planning_ms=1.) for p in plans],
                   events=[[],[dict(event,lateral_mm=.310001)]])
        observed = [np.zeros((3,7)) for _ in range(3)]
        stream = observed,[],[observed[0]],dict(pre=[],servo=[dict(requested=False)])
        seen = []
        def plan(*args,last_event):
            seen.append((args[5],last_event))
            return deepcopy(plans[len(args[-1])])
        policy = SimpleNamespace(events=[event],feedback=lambda *_: np.array([.00031,.0]))
        controller = SimpleNamespace(plan=plan,select_servo=lambda mode,k,p: policy if k else None)
        def execute():
            with patch.object(replay,'reconstruct',return_value=stream), \
                 patch.object(replay,'schedule',return_value=[(1,3)]):
                return replay.episode(z,log,None,[None]*3,controller)
        self.assertEqual(execute()['decisions'],3)
        self.assertEqual(seen,[('full',None),('full',None),('full',event)])
        z['servo_delta'][0,1] += 2.e-8
        with self.assertRaises(AssertionError):
            execute()
        z['servo_delta'][0,1] = 0.
        log['plans'][1]['commands'][0][0] += .001
        with self.assertRaises(AssertionError):
            execute()
