"""Causal inference, physical labels and historical split integrity for V78."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


class TraceTests(unittest.TestCase):
    def test_simultaneous_pairs_and_contact_clock(self):
        from drive_lab.windows import labels
        q = np.zeros((40,3,13))
        q[...,6] = 1.
        q[2:,:,12] = [4.,-1.,-.5]
        q[9:,0,12] = -2.
        q[15:,0,12] = 0.
        c = np.zeros((39,3,3))
        c[1,0,1:] = [.01,.02]
        inertia = np.stack([np.eye(3)*v for v in (2.,3.,4.)])
        row = labels(q,inertia,[0,39],c,240)[0]
        self.assertEqual(row[1],2)
        self.assertAlmostEqual(row[0],.03)
        # Both neighbors enter simultaneously. The target change is counted once.
        np.testing.assert_allclose(row[2:8],[0.,0.,8.,0.,0.,-5.])
        np.testing.assert_allclose(row[8:11],[8.,-4.,0.])
        self.assertAlmostEqual(row[-1],(7.*4-6.*2)/240)
        with self.assertRaises(ValueError):
            labels(q,inertia,[0,39],c,120)


@unittest.skipIf(torch is None,'Requires PyTorch')
class DriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from drive_lab import fit,world,windows
        cls.fit,cls.world = fit,world
        cls.data,cls.masks = fit.dataset()
        cls.net = world.load()
        with np.load(windows.DIR/'windows.npz',allow_pickle=False) as z:
            cls.keys = z['key']
        mask = (cls.data['h']==4)&(cls.data['count']<7)
        cls.inputs = [cls.data[k][mask][:3] for k in windows.INPUTS]

    def test_layout_groups_and_no_future_data(self):
        groups = [set(self.keys[self.masks[k]]) for k in ('inner','calibration','hold')]
        self.assertTrue(all(groups))
        for i,g in enumerate(groups):
            self.assertFalse(any(key.startswith('drive/') for key in g))
            for h in groups[i+1:]:
                self.assertTrue(g.isdisjoint(h))
        self.assertEqual(set(self.keys),set.union(*groups))
        self.assertEqual(groups[0]|groups[1],set(self.keys[self.masks['train']]))

    def test_decay_is_signed_and_dissipative(self):
        peak = torch.tensor([-1.,0.,2.],dtype=torch.double,requires_grad=True)
        rate = torch.tensor([7.,2.,13.],dtype=torch.double,requires_grad=True)
        values,integral = self.world.decay(peak,rate)
        self.assertTrue((values.abs().diff(dim=1)<=0.).all())
        self.assertTrue((integral*peak>=0.).all())
        torch.testing.assert_close(values[:,-1],peak*torch.exp(-.1*rate))
        self.assertTrue(torch.autograd.gradcheck(self.world.decay,(peak,rate)))

    def test_causality_freeze_and_gradient(self):
        x = [q.clone() for q in self.inputs]
        x[1].requires_grad_(True)
        out,aux = self.net(*x,details=True)
        ref = self.world.load(self.world.robot.v76.WORLD)(*x)
        torch.testing.assert_close(out[:,:,:2],ref[:,:,:2])
        self.assertTrue(all(not p.requires_grad for p in self.net.prior.parameters()))
        torch.testing.assert_close(out[:,:,2:6].norm(dim=-1),torch.ones_like(out[:,:,6]))
        self.assertTrue((out[:,:,6].abs()<=.54).all())
        self.assertTrue((aux[:,:,0]>=0).all())
        self.assertTrue((aux[:,:,7]>0).all())
        for n in (1,2,3):
            short = self.net(x[0],x[1][:,:n],x[2][:,:n],*x[3:])
            torch.testing.assert_close(short,out[:,:n])
        out[0,-1,6].backward()
        for g in (x[1].grad[0,0],self.net.exchange[0].weight.grad,self.net.memory.grad):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(float(g.norm()),1.e-14)

    def test_batch_and_padding(self):
        x = [q.clone() for q in self.inputs]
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
