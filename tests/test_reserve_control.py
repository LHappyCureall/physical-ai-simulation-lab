"""Exercise the deployed controller without the Isaac Sim runtime."""
from pathlib import Path
import json
import unittest

import numpy as np

from object_lab.observations import digest
from reach_lab import contact
from reserve_lab import criteria,lift,planner,promotion,robot,servo


def layout():
    state = np.zeros((3,7))
    state[:,:2] = [[.42,0.],[.51,.12],[.55,-.11]]
    state[:,6] = 1.
    return state


class TestRemaining(unittest.TestCase):
    def test_roster(self):
        for block,n in [('gate',3),('paired',27),('ablate',3)]:
            modes,scenes,source = robot.protocol(block)
            self.assertIn('full',modes)
            self.assertEqual(len(scenes),4)
            self.assertTrue(all(len(source(s))==n for s in scenes))
        self.assertEqual(robot.protocol('deploy')[0],('v46','full'))

    def test_assets(self):
        frozen = json.loads((robot.ROOT/'freeze.json').read_text())
        self.assertEqual(frozen['weights'],promotion.assets())
        for p,d in frozen['sources'].items():
            self.assertEqual(d,digest(Path(__file__).resolve().parents[1]/p))

    def test_triggers(self):
        self.assertFalse(planner.trigger(dict(urgency=.399,shortfall_mm=5.9)))
        self.assertTrue(planner.trigger(dict(urgency=.4,shortfall_mm=0.)))
        self.assertTrue(planner.trigger(dict(urgency=.01,shortfall_mm=6.)))

    def test_bridges(self):
        state = layout()
        geometry = contact.frame(state,[np.zeros((1,2))]*3)
        for remaining in (2,3):
            u = planner.bridges(state,np.array([.5,0.]),geometry,.3,remaining,
                                dict(progress_mm=8.))
            self.assertTrue(0<len(u)<=81)
            self.assertTrue(np.all(contact.screen(geometry,u,margin=.004)))
            self.assertTrue(np.all(u[:,2]>u[:,0]))
            self.assertGreater(len(np.unique(u[:,4])),1)
        with self.assertRaises(ValueError):
            planner.bridges(state,np.array([.5,0.]),geometry,.3,1,dict(progress_mm=8.))

    def test_lift_bound(self):
        state = layout()
        path = np.tile(state,(2,5,3,1,1))
        path[0,:,0:,0,0] += .012
        path[0,:,1:,1,0] += .019
        path[1,:,2,2,1] += .016
        raw = np.zeros((2,5,3))
        raw[0,4,2] = .021
        raw[0,1,0] = .018
        before = path.copy()
        result = lift.protect(lift.load(),state,path,raw,state)
        self.assertTrue(np.all(result>=raw))
        self.assertGreater(result[0,0,1],.019)
        self.assertGreater(result[1,2,2],.020)
        np.testing.assert_array_equal(before,path)

    def test_memory(self):
        state = layout()
        path = np.tile(state,(1,5,3,1,1))
        path[:,:,:,1,1] += .018
        result = lift.protect(lift.load(),state,path,np.zeros((1,5,3)),state)
        self.assertGreater(result[0,0,0],result[0,0,1])
        self.assertAlmostEqual(result[0,0,2],result[0,0,1])

    def test_release_schedule(self):
        cmd = np.array([.35,0.,.46,0.,.4])
        for fast,rate in ((True,30.),(False,15.)):
            guard = servo.Guard(fast,False)
            ticks = list(guard.schedule(cmd))
            self.assertEqual(servo.frequency(guard),rate)
            self.assertTrue(ticks[0]==48 and min(ticks)<96<=max(ticks)<134)
            self.assertEqual(ticks[1]-ticks[0],int(240/rate))
        self.assertIsNone(servo.select('full',1,dict(commands=[])))
        self.assertIsNone(servo.select('full',0,dict(commands=[cmd])))

    def test_release_never_reaccelerates(self):
        cmd = np.array([.35,0.,.46,0.,.4])
        origin = layout()
        obs = origin.copy()
        obs[1,0] += .018
        guard = servo.Guard(True,False)
        request = guard.feedback(obs,origin,origin,cmd[2:4],cmd,origin,88,np.zeros(2))
        self.assertLess(request[0],0.)
        obs[:] = np.nan
        for tick in range(96,134,8):
            after = guard.feedback(obs,origin,origin,cmd[2:4],cmd,origin,tick,request)
            self.assertTrue(np.isfinite(after).all())
            self.assertAlmostEqual(request[1],after[1])
            self.assertLessEqual(after[0],request[0]+1.e-10)
            self.assertLessEqual(np.linalg.norm(after),.0100001)
            request = after

    def test_strict_promotion(self):
        def record(n,count,ms=79.9,drift=2):
            return dict(layouts=n,successes=count,breaches=drift,p95_ms=ms)
        gate = dict(v112=record(12,7),full=record(12,7))
        panel = dict(v112=record(108,80),full=record(108,82))
        self.assertEqual(criteria.review(gate,panel,True,30,9.9)['default'],'full')
        for n,t,d,w,upper in [(81,79.,2,30,9.),(82,80.,2,30,9.),(82,79.,3,30,9.),
                               (82,79.,2,29,9.),(82,79.,2,30,10.)]:
            panel['full'] = record(108,n,t,d)
            self.assertEqual(criteria.review(gate,panel,True,w,upper)['default'],'v46')
        self.assertEqual(promotion.active(Path('nonexistent-v116-registry')),'v46')
