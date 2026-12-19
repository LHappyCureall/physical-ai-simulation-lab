"""Verify kinematic contact, frame translation and causal free rollouts."""
import unittest
import numpy as np
import torch

from coupled_lab.engine import Engine
from coupled_lab.model import rollout,V25
from coupled_lab.paddle import predict
from implicit_lab.model import rollout as legacy
from pose_lab.protocol import commands_for
from pose_lab.score import distance
from recursive_lab.model import inputs
from spatial_lab.model import load
from spatial_lab.robot import arm_layout,robot


class PaddleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = arm_layout('dev')
        cls.state = robot('dev')[0][0][None]
        cls.z = np.zeros((1,3,8))
        cls.weights = load(V25)

    def test_tool_drives_a_resting_object_beyond_arena_walls(self):
        s = np.repeat(self.state,3,axis=0)
        s[2,:,0] -= .32
        cmd = commands_for(s[:,0],.005,0.,0.,.40)
        cmd[1,[1,3]] = -.28
        result = predict(s,cmd,self.layout,self.z,self.weights)
        self.assertGreater(result[0,0,0]-s[0,0,0],.01)
        np.testing.assert_allclose(result[1,:,:2],s[1,:,:2],atol=.0001)
        np.testing.assert_allclose(result[0,:,:2]-s[0,:,:2],result[2,:,:2]-s[2,:,:2],atol=.0001)

    def test_analytic_kinematic_point_releases_rest_and_has_gradient(self):
        state,shape = inputs(self.state,self.layout,self.z)
        p,R,_,_ = state
        offset = self.layout[0][0]
        tile = p[:,0]+R[:,0,:,:2]@torch.tensor(offset,dtype=p.dtype)
        speed = torch.tensor([[.5,0.,0.]],dtype=p.dtype,requires_grad=True)
        tool = tile-torch.tensor([.025,0.,0.],dtype=p.dtype),speed
        out = Engine(3,'cpu',torch.float64,hand=True).step(
            state,torch.zeros_like(p),shape,None,tool=tool)
        grad, = torch.autograd.grad(out[2][0,0,0],speed)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().max(),1.e-6)

    def test_scalar_baseline_and_future_action_isolation(self):
        s = self.state.copy()
        s[...,0] -= .5
        force = np.zeros((1,24,3,3))
        force[:,12:,0,0] = 2.
        x,info = rollout(s,force,self.layout,self.weights,self.z,'v25',stats=True)
        y = legacy(s,force,self.layout,self.weights,self.z,'fixed')
        for diff in distance(x,y):
            self.assertLess(diff.max(),1.e-5)
        self.assertEqual(info['inner'],180)
        pred = rollout(s,force,self.layout,self.weights,self.z)
        one = rollout(s,force[:,:12],self.layout,self.weights,self.z)
        np.testing.assert_allclose(pred[:,:1],one,atol=1.e-10)
