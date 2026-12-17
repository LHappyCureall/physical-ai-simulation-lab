"""Dynamics invariants, checked with PyTorch when installed."""
import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Optional training dependency PyTorch")
class DynamicsTests(unittest.TestCase):
    def setUp(self):
        from world_lab.model import ImpulseGraph
        torch.manual_seed(1)
        self.net = ImpulseGraph().eval()
        self.s = torch.tensor([[[-.055,0.,.4,0.],[.055,0.,-.5,0.],[.22,.3,.1,.1]]])
        self.a = torch.tensor([[[.22,.05],[.25,.05],[.26,.045]]])
        self.j = torch.zeros_like(self.s[...,:2])
        self.j[0,0,0]=.03
        # Exercise an active edge regardless of random initial weights.
        with torch.no_grad():
            self.net.edge[-1].bias[0] = 2.

    def test_equivariance_and_momentum(self):
        out=self.net(self.s,self.s,self.a,self.j)
        order=[1,2,0]
        other=self.net(self.s[:,order],self.s[:,order],self.a[:,order],self.j[:,order])
        torch.testing.assert_close(other,out[:,order])
        mass=self.a[...,:1]
        torch.testing.assert_close(((out[...,2:]-self.s[...,2:])*mass).sum(1),self.j.sum(1))
        self.assertGreater(float(out[0,1,2].detach()),-.5)

    def test_ballistic_control_and_reflection(self):
        from world_lab.model import rollout
        init = torch.tensor([[[.54,.1,.6,0.]]])
        mat = torch.tensor([[[.25,.05]]])
        seq = torch.zeros(1,2,1,2)
        seq[:,1,:,1]=.05
        for model in (None,self.net):
            result=rollout(model,init,mat,seq)
            np.testing.assert_allclose(result[0,1,0].numpy(), [.542,.1,-.48,0.],atol=1e-6)
            self.assertAlmostEqual(float(result[0,2,0,3]),.2,places=5)

    def test_head_on_gradients(self):
        from world_lab.unroll import loss_on_segment
        s=self.s[:,None].repeat(2,5,1,1)
        action=self.j[:,None].repeat(2,4,1,1)
        loss=loss_on_segment(self.net,(s,self.a.repeat(2,1,1),action),4,2)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.net.parameters()))
