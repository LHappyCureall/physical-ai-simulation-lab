"""Regression checks for V53 inverse search, V55 deployment and held-out roles."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from object_lab.protocol import TEST
from reach_lab import contact
from terminal_lab import robot, backward, promotion, planner


class ControllerTest(unittest.TestCase):
    def test_domains(self):
        self.assertEqual(robot.independence()['v56'],116)
        adaptation = [row for block,group in robot.SCENES.items() if block!='test' for row in group]
        for mu,ids in robot.SCENES['test']:
            self.assertTrue(set(ids)<=set(TEST))
            self.assertTrue(all(set(ids).isdisjoint(z) and mu!=f for f,z in adaptation))

    def test_reachable_set(self):
        state,goal,_ = robot.protocol('round1')[2]('low')[0]
        state[0,:2] = goal-[.045,0.]
        layout = robot.arm_layout('low','round1')
        t = backward.Terminal(state,state.copy(),goal,layout,2,'full',.33)
        self.assertTrue(t.joint)
        self.assertTrue(len(t.points))
        self.assertEqual(t.inverse_cost(state[None]).shape,(1,))
        end = state.copy()
        end[0,:2] = goal
        self.assertAlmostEqual(float(t.inverse_cost(end[None])[0]),0.)
        geom = contact.frame(state,layout)
        u,ids = t.initial(geom,dict(follow=None,moves=1),2)
        self.assertTrue(len(u) and contact.screen(geom,u).all())
        self.assertFalse(ids.any())
        with self.assertRaises(ValueError):
            backward.Terminal(state,state,goal,layout,3,'full',.3)

    def test_online_intervention(self):
        state,goal,_ = robot.protocol('round1')[2]('low')[0]
        cmd = [.34,.01,.48,.02,.44]
        path = state.copy()
        path[0,:2] += [.05,0.]
        row = dict(commands=[cmd],body=0,path=[path.tolist()],feasible=True,cost_m=.04,
                   raw_peaks_mm=[[13.]]*5,q=.4,risk=.1,peak_mm=13.,sigma_mm=2.)
        from copy import deepcopy
        from continual_lab import response
        from terminal_lab import onset
        cache = dict(continual=response.load(robot.MODEL)['full'],onset=onset.load())
        results = []
        for mode in ('full','noonset'):
            opts = [deepcopy(row),dict(deepcopy(row),feasible=False,cost_m=-1.)]
            plan = dict(horizon=dict(finalists=opts,selected=0),estimated_friction=.22,estimated_mass=.2)
            planner.rerank(plan,state,goal,2,cache,mode,[(state,None,state,.22)])
            self.assertEqual(plan['horizon']['selected'],0)
            self.assertTrue(plan['horizon']['learning']['joint'])
            self.assertAlmostEqual(sum(opts[0]['event_p']),1.)
            results.append((plan['cost_m'],opts[0]['onset_cost_m']))
        self.assertGreater(results[0][1],0.)
        self.assertEqual(results[1][1],0.)
        self.assertAlmostEqual(results[0][0]-results[1][0],results[0][1])

    def test_gate(self):
        v46 = dict(trials=8,successes=3,breaches=2,p95_ms=109.)
        candidate = dict(v46,successes=4,p95_ms=119.99)
        self.assertEqual(promotion.decision(v46,candidate)['active'],'full')
        for fail in [dict(successes=3),dict(breaches=3),dict(p95_ms=120.)]:
            self.assertEqual(promotion.decision(v46,dict(candidate,**fail))['active'],'v46')
        for corrupt in [dict(trials=7),dict(p95_ms=float('nan'))]:
            with self.assertRaises(ValueError):
                promotion.decision(v46,dict(candidate,**corrupt))
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(promotion.active(Path(folder)),'v46')

    def test_retention(self):
        from pose_lab.audit import read
        from continual_lab import train as v51
        info = read(robot.MODEL.parent/'training.json')
        self.assertFalse(any(k.startswith(('qualify','paired','ablate')) for k in info['inputs']))
        for r in info['sessions']:
            if not r['rollback']:
                self.assertFalse(v51.regressions(r['retention_after'],r['retention_before']))
                self.assertLess(v51.losses(r['validation_after']),v51.losses(r['validation_before']))
