"""Signed angular momentum, frozen baselines and causal state corrections."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


class LabelTests(unittest.TestCase):
    def test_fixed_origin_orbital_and_external_impulse(self):
        from bound_lab.windows import balance
        state = np.zeros((31,3,13))
        state[...,6] = 1.
        state[:,1,0] = 1.
        state[0,0,12] = 2.
        state[6,0,12] = -1.
        state[6,1,12] = .5
        state[6,1,8] = 1.
        inertia = np.stack([np.eye(3)]*3)
        mass = np.array([.5,2.,1.])
        labels = balance(state,inertia,mass,[0,30],240)
        np.testing.assert_allclose(labels[0,0],[-3.,2.5,-.5])
        np.testing.assert_allclose(labels[0,1],[1.,-2.5,-1.5])
        state[...,:3] += [5.,2.,0.]
        np.testing.assert_allclose(balance(state,inertia,mass,[0,30],240),labels)
        with self.assertRaises(ValueError):
            balance(state,inertia,mass,[0,30],120)


@unittest.skipIf(torch is None,'Requires PyTorch')
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bound_lab import fit, world, windows
        cls.world = world
        cls.data,cls.masks = fit.dataset()
        cls.net = world.load()
        with np.load(windows.DIR/'windows.npz',allow_pickle=False) as z:
            cls.keys = z['key']
        mask = (cls.data['h']==4)&(cls.data['count']<7)
        cls.inputs = [cls.data[k][mask][:3] for k in windows.INPUTS]

    def test_layouts_disjoint_and_unseen(self):
        groups = [set(self.keys[self.masks[k]]) for k in ('inner','calibration','hold')]
        self.assertTrue(all(groups))
        for i,g in enumerate(groups):
            self.assertFalse(any(k.startswith('bound/') for k in g))
            for h in groups[i+1:]:
                self.assertTrue(g.isdisjoint(h))
        self.assertEqual(set(self.keys),set.union(*groups))
        self.assertEqual(groups[0]|groups[1],set(self.keys[self.masks['train']]))

    def test_projection_and_reversal(self):
        raw = torch.tensor([[1.,2.,0.]],dtype=torch.double,requires_grad=True)
        projected = self.world.project(raw)
        torch.testing.assert_close(projected,raw.new_tensor([[0.,1.,1.]]))
        torch.testing.assert_close(projected,self.world.project(projected))
        self.assertTrue(torch.autograd.gradcheck(self.world.project,(raw,)))
        peak = raw.new_tensor([1.]).requires_grad_(True)
        change = raw.new_tensor([[-2.,0.,1.]]).requires_grad_(True)
        tail,area = self.world.integrate(peak,change)
        torch.testing.assert_close(tail,raw.new_tensor([[-1.,-1.,0.]]))
        torch.testing.assert_close(area,raw.new_tensor([-.05]))
        self.assertTrue(torch.autograd.gradcheck(self.world.integrate,(peak,change)))

    def test_frozen_prior_causal_and_gradient(self):
        x = [t.clone() for t in self.inputs]
        x[1].requires_grad_(True)
        out,a = self.net(*x,details=True)
        ref = self.world.load(self.world.robot.v80.WORLD)
        torch.testing.assert_close(self.net.prior.state_dict(),ref.state_dict(),rtol=0.,atol=0.)
        torch.testing.assert_close(out[...,:2],ref(*x)[...,:2],rtol=0.,atol=0.)
        self.assertFalse(any(p.requires_grad for p in self.net.prior.parameters()))
        torch.testing.assert_close(out[...,2:6].norm(dim=-1),torch.ones_like(out[...,6]))
        self.assertTrue((out[...,6].abs()<=.54).all())
        self.assertLess(float((a['inc'][...,0]+a['inc'][...,1]-a['inc'][...,2]).abs().max().detach()),1.e-15)
        for n in (1,2,3):
            prefix = self.net(x[0],x[1][:,:n],x[2][:,:n],*x[3:])
            torch.testing.assert_close(prefix,out[:,:n])
        out[0,-1,6].backward()
        for g in (x[1].grad[0,0],self.net.impulses[0].weight.grad,self.net.memory.grad):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(float(g.norm()),1.e-14)

    def test_batch_padding_and_non_target_invariance(self):
        x = [t.clone() for t in self.inputs]
        ref = self.net(*x)
        for row,count in zip(x[4],x[5]):
            row[int(count):] = .75
        torch.testing.assert_close(self.net(*x),ref)
        obs,u,g,props,tiles,n = [v[0].numpy() for v in x]
        args = (*props,[tiles[:int(n)]])
        many = self.world.batch(self.net,obs,[u[:1],u[:3],u],[g[:1],g[:3],g],*args)
        for k,(path,angle) in zip((1,3,4),many):
            one,shift = self.world.apply(self.net,obs,u[:k],g[:k],*args)
            np.testing.assert_allclose(path,one,rtol=0.,atol=1.e-10)
            np.testing.assert_allclose(angle,shift,rtol=0.,atol=1.e-10)
            np.testing.assert_array_equal(path[:,1:],g[:k,1:])
            np.testing.assert_array_equal(path[:,0,2],g[:k,0,2])
