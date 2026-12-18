"""Reference parity, causal windows and SE(3) scoring boundaries."""
from pathlib import Path
import unittest
import numpy as np
from object_lab.model import identify,run
from pose_lab.push import orient
from spatial_lab import model,planner
from spatial_lab.robot import robot,arm_layout
from spatial_lab.score import impacts


class SpatialModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]/'reference/spatial'
        cls.w = model.load(cls.root/'model/weights.npz')
        cls.start,cls.goal,_ = robot('dev')[0]
        cls.layout = arm_layout('dev')

    def test_graph_and_impulse_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch is only needed for training')
        from spatial_lab.train import warm, rotation
        from object_lab.train import collate
        net = warm(self.root.parent,'cpu')
        net.load_state_dict({k:torch.from_numpy(t) for k,t in self.w.items() if k!='gain'})
        d = collate(self.root/'training',['s21val'],'cpu')
        z = identify(d['p'][:2].numpy(),self.w,4)
        args = [d['x'][:2,0],d['g'][:2],d['a'][:2],torch.from_numpy(z),d['u'][:2,:6]]
        ref = run(*(q.numpy() for q in args),self.w,features=True)
        out = net(*args,d['edges'][:2],torch.ones(3),False,features=True)
        for a,b in zip(ref,out):
            np.testing.assert_allclose(a,b.detach().numpy(),atol=5.e-5,rtol=1.e-5)
        y,_,_,h = out
        p = y[...,:3]*torch.tensor([.12,.12,.01])+torch.tensor([0.,0.,.11])
        r = rotation(y[...,3:])
        twist = h[...,13:19].tanh()*torch.tensor(model.SPEED)
        shapes = (*self.layout,self.layout[0])
        inputs = [p,r,twist,torch.from_numpy(model.tiles(shapes)),torch.tensor([len(t) for t in shapes]),
                  torch.full((4,),.18),torch.full((4,),.31)]
        q,Q,v,w,_ = model.advance(*inputs)
        expected = model.advance(*(v.detach().numpy() for v in inputs))
        for a,b in zip((q,Q,v,w),expected):
            np.testing.assert_allclose(a.detach().numpy(),b,atol=3.e-4,rtol=.0001)
        (q.square().mean()+Q[...,0,1].mean()+w.square().mean()*.0001).backward()
        for param in (net.rnn.weight_hh_l0,net.edge.weight,net.readout[2].weight[20:]):
            grad = param.grad if param.is_leaf else net.readout[2].weight.grad[20:]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()),0.)

    def test_probe_only_physx_identification(self):
        from tempfile import TemporaryDirectory
        from spatial_lab.engine import estimate
        key = 's21five'
        with TemporaryDirectory() as directory:
            with np.load(self.root/'data'/f'{key}.npz') as z:
                np.savez(Path(directory)/f'{key}.npz', probe_state=z['probe_state'],
                         probe_force=z['probe_force'])
            estimates, meta = estimate(directory,key)
            with np.load(self.root/'engine'/f'{key}.npz') as archive:
                np.testing.assert_allclose(estimates,archive['props'],rtol=0.,atol=2.e-6)
            self.assertEqual(len(meta['model_sha256']),64)

    def test_causal_prediction(self):
        s = np.pad(self.start[None],((0,0),(0,0),(0,6)))
        s[...,:2] -= s[:,:1,:2].copy()
        f = np.zeros((1,60,3,3),'f')
        z = np.zeros((1,3,8),'f')
        a,e = model.forecast(s,f,self.layout,self.w,z)
        f[:,36:,2,2] = 1.1
        b,_ = model.forecast(s,f,self.layout,self.w,z)
        np.testing.assert_allclose(a[:,:3],b[:,:3],atol=1.e-6)
        self.assertGreater(np.max(abs(a[:,3:]-b[:,3:])),1.e-5)
        np.testing.assert_allclose(np.linalg.det(orient(a)),1.,atol=1.e-6)
        self.assertTrue(np.isfinite(e['omega']).all() and (e['rms']>0).all())

    def test_probe_and_turn(self):
        models = planner.load_models(self.root/'model/weights.npz')
        p = [planner.plan(self.start,self.goal,3,models,self.layout,key,[]) for key in ('spatial','orient')]
        self.assertEqual(p[0]['commands'],p[1]['commands'])
        self.assertAlmostEqual(sum(p[0]['hypotheses']),1.)
        branches = self.start[None,None].copy()
        ref = self.start[0,3:7]
        branches[...,3:7] *= -1
        np.testing.assert_allclose(planner.turn_cost(ref,self.start[None],branches),0.,atol=1.e-9)

    def test_impacts_and_incomplete_windows(self):
        events = np.zeros((2,300,3,3))
        events[0,[5,17,30,262],0,1] = .01
        events[1,[8,150],0,1] = .0005
        ix = impacts(events)
        self.assertEqual(ix['1'],[(0,0)])
        self.assertEqual(ix['2'],[(0,2)])
        self.assertEqual(ix['4'],[])
