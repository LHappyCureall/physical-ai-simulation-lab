"""Shared model, withheld shape IDs and causal orientation checks."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from unified_lab.shapes import catalog, orbit, cells, indices, DEV, TEST, LONG
from unified_lab.model import forecast, run
from unified_lab.inertial import stabilize
from unified_lab.observations import twist
from unified_lab.score import refreshed
from unified_lab.planner import plan


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        self.layout = cells('val')
        self.s = np.zeros((2,3,13))
        self.s[...,2] = .28
        self.s[...,6] = 1.

    def test_shape_holdout(self):
        groups = [min(orbit(g)) for g in catalog()]
        self.assertEqual(len(set(groups)),71)
        for k in ('train','armtrain'):
            seen = set(indices(k).ravel())
            self.assertEqual(len(seen),62)
            self.assertFalse(seen.intersection(DEV+TEST+LONG))

    def test_twist_and_occlusion(self):
        p = np.repeat(self.s[0:1,:,:7],3,axis=0)
        p[:,:,3:] = Rotation.from_rotvec(np.array([0,1,1.5])[:,None]*[0,0,.01]).as_quat()[:,None]
        p[-1,:,3:] *= -1
        np.testing.assert_allclose(twist(p)[:,12],.6)
        p[1,0] = np.nan
        self.assertIsNone(twist(p))

    def test_inertia_uses_world_axes(self):
        self.s[...,3:7] = Rotation.from_rotvec([.5,0,0]).as_quat()
        self.s[...,9] = 1.
        self.s[:,0,12] = 3.
        pred = np.zeros((2,3,3,7))
        out = stabilize(self.s,pred,self.layout)
        expected = Rotation.from_rotvec([0,0,.3])*Rotation.from_rotvec([.5,0,0])
        np.testing.assert_allclose(out[0,0,0,3:],expected.as_quat())
        np.testing.assert_allclose(out[0,1,1,3:],self.s[0,1,3:7])
        np.testing.assert_array_equal(pred[:,2],out[:,2])

    def test_refresh_boundary_and_missed_burst(self):
        def repeat(s,f,layout,net):
            return np.repeat(s[:,None,:,:7],f.shape[1]//12,axis=1)
        updates = np.repeat(self.s[:,None],2,axis=1)
        updates[:,0,:,0] += .10
        updates[:,1,:,0] += .20
        updates[1,1,0,:] = np.nan
        with patch('unified_lab.score.forecast',side_effect=repeat):
            pred,_ = refreshed(self.s,np.zeros((2,72,3,3)),self.layout,None,updates,5)
        np.testing.assert_allclose(pred[:,:,0,0],[[0,0,.1,.1,.2,.2],[0,0,.1,.1,.1,.1]])

    def test_guard_keeps_near_tie(self):
        pose = self.s[0,:,:7].copy()
        pose[:,0] = .46
        old = [[.374,.0,.48,.01,.34]]
        def motion(states,cmds,*args):
            q = states.copy()
            q[:,0,0] += .04
            return q
        with patch('unified_lab.planner.push',side_effect=motion):
            result = plan(pose,np.array([.50,0]),1,{},self.layout,guarded=True,incumbent=old)
        self.assertTrue(result['retained'])
        self.assertEqual(result['commands'],old)

    def test_joint_gru_parity_and_future_isolation(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch only needed for parity')
        from unified_lab.train import World
        torch.manual_seed(100)
        model = World()
        weights = {k:v.detach().numpy() for k,v in model.state_dict().items()}
        for t in (10,120):
            x,u = torch.randn(2,108),torch.randn(2,t,9)
            pred = model(x,u).detach().numpy().reshape(2,t,18)
            np.testing.assert_allclose(run(x.numpy(),u.numpy(),weights),pred,atol=1.e-6)
        force = np.zeros((2,120,3,3))
        base = forecast(self.s,force,self.layout,weights)
        force[:,60:,0] = 5.
        other = forecast(self.s,force,self.layout,weights)
        np.testing.assert_allclose(base[:,:5],other[:,:5],atol=1.e-6)
        self.assertGreater(abs(other[:,5:]-base[:,5:]).max(),1.e-4)
