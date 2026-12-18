"""Checks on the deployment interface, gradients, information boundaries and planner decisions."""
from pathlib import Path
import unittest
import numpy as np
from pose_lab.push import orient
from object_lab.model import identify, control, geometry, encode
from constrained_lab import planner, model
from constrained_lab.robot import robot, arm_layout


class ConstrainedModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]/'reference/constrained'
        cls.w = planner.load_models(cls.root/'model/weights.npz')
        cls.start,cls.goal,_ = robot('dev')[0]
        cls.layout = arm_layout('dev')

    def test_training_inference_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Training parity requires PyTorch')
        from constrained_lab.train import warm,rotation
        from object_lab.train import collate
        net = warm(self.root.parent/'objects','cpu')
        w = self.w[0]
        net.load_state_dict({k:torch.from_numpy(a) for k,a in w.items() if k!='gain'})
        d = collate(self.root/'training',['c19val'],'cpu')
        z = identify(d['p'][:2].numpy(),w,4)
        args = (d['x'][:2,0],d['g'][:2],d['a'][:2],torch.from_numpy(z),d['u'][:2,:8])
        y,log,edge,k = model.components(*(x.numpy() for x in args),w)
        pred,sigma,logits,extra = net(*args,d['edges'][:2],torch.ones(3),False,features=True)
        modes = torch.stack((pred,pred+extra[...,:6],pred+extra[...,6:12]),2)
        for a,b in [(y,modes),(log,sigma),(edge,logits),(k,.5+torch.sigmoid(extra[...,12]))]:
            np.testing.assert_allclose(a,b.detach().numpy(),atol=.00004,rtol=.00002)
        p = modes[...,:3]*torch.tensor([.22,.22,.10])+torch.tensor([0.,0.,.11])
        r = rotation(modes[...,3:])
        tile = torch.tensor(model.tiles((*self.layout,self.layout[0])))
        fixed = model.solve(p,r,tile,torch.full((4,),.2),torch.ones(4),.5+torch.sigmoid(extra[:,:,None,:,12]))
        fixed.square().mean().backward()
        for layer in (net.rnn.weight_hh_l0,net.readout[2].weight,net.edge.weight):
            self.assertTrue(torch.isfinite(layer.grad).all())
            self.assertGreater(float(layer.grad.abs().sum()),0.)

    def test_outputs_and_symmetry(self):
        rng = np.random.default_rng(19)
        s = np.pad(self.start[None],((0,0),(0,0),(0,6)))
        s[...,:2] -= s[:,:1,:2].copy()
        f = rng.uniform(-.2,.2,(1,36,3,3)).astype('f')
        z = rng.standard_normal((1,3,8)).astype('f')
        a,e = model.forecast(s,f,self.layout,self.w[0],z)
        self.assertEqual(e['hypotheses'].shape,(1,3,3,3,7))
        self.assertTrue(np.all(e['rms']>0))
        np.testing.assert_allclose(e['hypotheses'][:,:,0],a)
        np.testing.assert_allclose(np.linalg.det(orient(e['hypotheses'])),1.,atol=1.e-6)
        idx = [1,2,0]
        b,_ = model.forecast(s[:,idx],f[:,:,idx],[self.layout[i] for i in idx],self.w[0],z[:,idx])
        np.testing.assert_allclose(b,a[:,:,idx],atol=.00002)
        self.assertGreater(float(np.std(e['hypotheses'],axis=2).max()),.0001)

    def test_belief_and_guard(self):
        s,g = self.start,self.goal
        def plan(mode,h):
            return planner.plan(h[-1][2] if h else s,g,3-len(h),self.w,self.layout,mode,h)
        a,b = plan('active',[]),plan('guard',[])
        np.testing.assert_array_equal(a['commands'],b['commands'])
        self.assertGreater(a['probe_gain'],0.)
        self.assertGreater(a['evaluated'],plan('fixed',[])['evaluated'])
        trace = [(s,np.array(a['commands'][0]),np.array(a['predicted'][0]),.095)]
        u = plan('guard',trace)
        np.testing.assert_array_equal(u['commands'],plan('active',trace)['commands'])
        self.assertEqual(len(u['commands']),2)
        trace.append((trace[-1][2],np.array(u['commands'][0]),np.array(u['predicted'][0]),.24))
        v = plan('guard',trace)
        self.assertIn('retained',v)
        if v['retained']:
            np.testing.assert_array_equal(v['commands'][0],u['commands'][1])
        for row in (a,u,v):
            self.assertAlmostEqual(sum(row['hypotheses']),1.)
            self.assertTrue(.12<=row['estimated_mass']<=.33)
        self.assertFalse(np.allclose(u['hypotheses'],v['hypotheses']))
        self.assertFalse(np.allclose(u['hypotheses'],a['hypotheses']))
        zero = [(s,trace[0][1],s,0.)]
        np.testing.assert_allclose(planner.update(zero,self.layout,self.w[0])[1],1./49)
        with self.assertRaises(ValueError):
            planner.plan(s,g,2,self.w,self.layout,'active',[])
