"""Momentum transfer, contact bounds and gradient checks on the actual recursive solver."""
import unittest
import numpy as np
import torch

from recursive_lab.engine import DT, Residual, Engine, mv, transform
from recursive_lab.model import inputs, forecast
from recursive_lab.paddle import predict
from pose_lab.geometry import FLOOR, HEIGHT
from unified_lab.shapes import catalog, offsets


class RecursiveDynamics(unittest.TestCase):
    def setUp(self):
        self.layout = [offsets(catalog()[i]) for i in (9,4)]
        self.s = np.zeros((1,2,13))
        self.s[...,0] = (-.11,.11)
        self.s[...,2] = .31
        self.s[...,6] = 1
        self.s[...,7] = (.2,-.2)
        self.s[...,10:] = [2.,-3.,4.]
        self.z = np.zeros((1,2,8))
        self.engine = Engine(2,'cpu',torch.float64)
        self.u = torch.zeros((1,2,3),dtype=torch.float64)

    def test_propagates_spatial_momentum_instead_of_body_spin(self):
        state,shape = inputs(self.s,self.layout,self.z)
        p,R,v,L = state
        for _ in range(6):
            state = self.engine.step(state,self.u,shape)
        torch.testing.assert_close(state[3],L*(1-.1*DT)**6)
        self.assertGreater(float((state[1]-R).abs().max()),.1)
        torch.testing.assert_close(torch.linalg.det(state[1]),torch.ones(1,2,dtype=torch.float64))
        self.assertGreater(float((state[0]-p).abs().max()),.02)
        self.assertGreater(float((mv(transform(state[1],shape[-1]),state[3])
                                  -mv(transform(R,shape[-1]),state[3])).norm()),.01)

    def test_solver_gradient_crosses_multiple_steps(self):
        self.s[...,2] = FLOOR+HEIGHT/2+.003
        self.s[...,9] = -.55
        state,shape = inputs(self.s,self.layout,self.z)
        learned = Residual().double()
        force = self.u.clone().requires_grad_(True)
        x,d = self.engine.step(state,force,shape,learned,diagnostics=True)
        base = self.engine.step(state,force,shape)
        for a,b in zip(base,x):
            torch.testing.assert_close(a,b)
        self.assertGreater(float(d['load'].detach().max()),.001)
        tangent = d['impulse']-d['normal']*d['load']
        self.assertTrue((tangent.norm(dim=-1,keepdim=True)<=1.e-10+d['friction']*d['load']).all())
        for k in range(3):
            x = self.engine.step(x,self.u,shape,learned)
        (x[0][0,0,0]+x[1][0,0,0,1]).backward()
        for t in (learned[4].bias,force):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertGreater(float(t.grad.abs().max()),1.e-8)

    def test_forecast_causal_at_bin_boundaries(self):
        f = np.zeros((1,36,2,3))
        base = forecast(self.s,f,self.layout,None,self.z,'multi')
        f[:,24:,0,0] = 2.
        moved = forecast(self.s,f,self.layout,None,self.z,'multi')
        np.testing.assert_array_equal(base[:,:2],moved[:,:2])
        self.assertGreater(np.abs(base[:,2]-moved[:,2]).max(),.01)

    def test_driven_paddle_moves_the_target(self):
        self.s[0,:,0] = [0.,.19]
        self.s[0,:,2] = FLOOR+HEIGHT/2
        cmd = np.array([[-.086,0.,.03,0.,.40]])
        end = predict(self.s[...,:7],cmd,self.layout,self.z,None,'multi')
        self.assertGreater(end[0,0,0],.02)
        self.assertTrue(np.isfinite(end).all())
        np.testing.assert_allclose(np.linalg.norm(end[...,3:],axis=-1),1.,atol=1.e-7)

    def test_readout_decays_on_the_shorter_arc(self):
        from recursive_lab.blend import blend
        from scipy.spatial.transform import Rotation
        old = np.repeat(self.s[:,None,:,:7],10,axis=1)
        rec = old.copy()
        rec[...,0] += .1
        rec[...,3:7] = -Rotation.from_euler('z',.5).as_quat()
        out = blend(old,rec,'1','1')
        np.testing.assert_allclose(out[:,-1,:,0]-old[:,-1,:,0],.1*np.exp(-1.))
        self.assertAlmostEqual(Rotation.from_quat(out[0,-1,0,3:]).magnitude(),.5*np.exp(-1.))
        np.testing.assert_allclose(blend(old,rec,'0','0'),old)

    def test_settled_body_releases_on_new_command(self):
        self.s[...,2] = FLOOR+HEIGHT/2
        self.s[...,7:] = 0.
        state,shape = inputs(self.s,self.layout,self.z)
        rest = self.engine.step(state,self.u,shape,settle=True)
        torch.testing.assert_close(rest[0],state[0])
        torch.testing.assert_close(rest[3],state[3])
        self.u[0,0,0] = 4.
        moved = self.engine.step(rest,self.u,shape,settle=True)
        self.assertGreater(float(moved[0][0,0,0]-state[0][0,0,0]),1.e-4)
