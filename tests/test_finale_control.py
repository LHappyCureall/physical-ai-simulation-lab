"""Tests for the matched-prefix audit, coupled MPC and byte-identical contact batching."""
from pathlib import Path
from unittest import TestCase,skipUnless
import shutil

import numpy as np

from reach_lab import contact
from finale_lab import branch_audit,checkpoint,criteria,dispatch,planner,promotion,robot,servo,tip


def layout():
    state = np.zeros((3,7))
    state[:,:2] = [[.42,0.],[.51,.12],[.55,-.11]]
    state[:,6] = 1.
    return state


class TestFinale(TestCase):
    def test_roster(self):
        for block,n in [('gate',3),('paired',27),('ablate',3)]:
            modes,scenes,source = robot.protocol(block)
            self.assertIn('full',modes)
            self.assertEqual(len(scenes),4)
            self.assertTrue(all(len(source(s))==n for s in scenes))
        self.assertEqual(robot.protocol('deploy')[0],('v46','full'))


    def test_restoration(self):
        p = layout()
        q = p.copy()
        q[:,3:] *= -1.
        self.assertEqual(branch_audit.gaps([q,p]),(0.,0.))
        q[2,0] += .0025
        self.assertAlmostEqual(branch_audit.gaps([q,p])[0],2.5)
        q[1,3:7] = [0.,np.sin(.08),0.,np.cos(.08)]
        self.assertAlmostEqual(branch_audit.gaps([q,p])[1],np.degrees(.16))

    def test_stitch(self):
        def sample(n,v):
            return dict(actions=np.zeros((n,5)),observed=np.zeros((n+1,3,7)),goal=np.zeros(2),
                        state=np.full((n*2+1,3,13),v),ticks=np.arange(0,n*2+1,2))
        s,orig = sample(1,2),sample(5,1)
        logs = dict(actions=[1]*5,plans=[{}]*5)
        _,data = checkpoint.stitch(dict(actions=[1],plans=[{}]),s,logs,orig)
        np.testing.assert_array_equal(data['ticks'],[0,2,4,6,8])
        np.testing.assert_array_equal(data['state'][:,0,0],[1]*6+[2]*3)
        s['goal'][0] = 1.
        with self.assertRaises(ValueError):
            checkpoint.stitch(logs,s,logs,orig)

    def test_joint(self):
        state = layout()
        g = contact.frame(state,[np.zeros((1,2))]*3)
        u = planner.pairs(state,np.array([.47,.01]),g,.4)
        self.assertGreater(len(u),0)
        self.assertTrue(contact.screen(g,u).all())
        for r in range(1,5):
            for mode in robot.BLOCKS['ablate'][2]:
                args = (state,state,np.array([.47,0.]),None,r,mode,.4)
                self.assertEqual(planner.Strategy(*args).joint,r==2 and mode!='noreturn')
                self.assertFalse(planner.Short(*args).joint)

    def test_risk(self):
        state = layout()
        state[0,3:] = [np.sqrt(.5),0.,0.,np.sqrt(.5)]
        self.assertAlmostEqual(tip.inclination(state[:,3:7])[0],90.)
        with self.assertRaises(ValueError):
            tip.inclination(np.zeros((1,4)))
        cmd = np.array([[.35,0.,.46,0.,.4]])
        a,p = tip.predict(tip.load(),state,cmd,state[None],.40)
        self.assertTrue(np.all(np.diff(p,axis=-1)<=0.))
        self.assertTrue(0.<=a[0]<=1.)
        f = dict(body=0,raw_peaks_mm=[[0.]],finish120=dict(tip=.16))
        plan = dict(commands=cmd.tolist(),horizon=dict(selected=0,finalists=[f],reserve=dict(active=False)))
        self.assertEqual(servo.frequency(servo.select('full',3,plan)),30.)
        self.assertEqual(servo.frequency(servo.select('notip',3,plan)),15.)
        self.assertEqual(servo.frequency(servo.select('v116',3,plan)),15.)

    def test_price_does_not_allow_drift(self):
        f = dict(commands=[[.35,0.,.46,0.,.4]],path=[layout().tolist()],cost_m=.1,feasible=False)
        planner.price([f],None,tip.load(),layout(),layout(),np.array([.46,0.]),.3,
                      dict(value=False,guard=True))
        self.assertFalse(f['feasible'])
        self.assertIsNone(f['finish120']['success'])
        self.assertEqual(f['finish120']['return_m'],0.)
        self.assertGreaterEqual(f['cost_m'],.1)

    @skipUnless(shutil.which('g++'),'needs native solver')
    def test_queue_dispatch(self):
        from fidelity_lab.native import Verifier
        from passage_lab.branch import Branch
        from reach_lab.robot import V33_WEIGHTS
        state = layout()
        state[:,2] = .116
        props = np.random.default_rng(120).uniform(-1.,1.,(5,3,8))
        u = np.tile([.37,0.,.44,0.,.38],(13,1))
        parts = robot.arm_layout('west')
        engine = Verifier(V33_WEIGHTS,workers=3)
        def measure():
            tree = Branch(engine,state,state,parts,props[0],{})
            roots = tree.extend(u,np.zeros(len(u),int))
            children = tree.extend(u[:4],[4,1,5,7],roots)
            paths,counts,peaks = engine.predict(state,children.commands,parts,props,reset_xy=state[:,:2])
            return roots.raw,children.raw,children.peaks,paths,counts,peaks
        try:
            before = measure()
            engine.dispatch = dispatch.launch
            after = measure()
            for a,b in zip(before,after,strict=True):
                np.testing.assert_array_equal(a,b)
        finally:
            engine.close()

    def test_strict_promotion(self):
        def record(n,count,ms=79.9,drift=2):
            return dict(layouts=n,successes=count,breaches=drift,p95_ms=ms)
        gate = dict(v116=record(12,7),full=record(12,7))
        panel = dict(v116=record(108,80),full=record(108,82))
        self.assertEqual(criteria.review(gate,panel,True,30,9.9)['default'],'full')
        for n,t,d,w,upper in [(81,79.,2,30,9.),(82,80.,2,30,9.),(82,79.,3,30,9.),
                               (82,79.,2,29,9.),(82,79.,2,30,10.)]:
            panel['full'] = record(108,n,t,d)
            self.assertEqual(criteria.review(gate,panel,True,w,upper)['default'],'v46')
        self.assertEqual(promotion.active(Path('nonexistent-v120-registry')),'v46')
