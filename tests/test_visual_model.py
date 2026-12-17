"""Causality and conservation on the trained V5/V6 paths."""
from pathlib import Path
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]/"reference/visual"


@unittest.skipIf(torch is None,"PyTorch optional for archived scoring")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from visual_lab.observer import load_observer
        from visual_lab.material import load_belief
        from visual_lab.train import load_model
        torch.set_num_threads(1)
        cls.model=load_model(ROOT/"models/tuned.npz")
        cls.encoder=load_observer(ROOT/"models/observer.npz")
        cls.belief=load_belief(ROOT/"models/material.npz")
        with np.load(ROOT/"test/predictions.npz") as d:
            cls.v=torch.tensor(d["vision"][:2])
            cls.a=torch.tensor(d["attrs"][:2])

    def test_no_future_measurement(self):
        from visual_lab.evaluate import predict
        changed=self.v.clone()
        changed[:,6,:,0]+=.007
        for hidden in (True,False):
            options=dict(belief=self.belief) if hidden else dict(attrs=self.a)
            p=predict(self.v,self.model,self.encoder,period=3,**options)
            q=predict(changed,self.model,self.encoder,period=3,**options)
            np.testing.assert_array_equal(p[:,:7],q[:,:7])
            self.assertGreater(abs(p[:,7]-q[:,7]).max(),.001)

    def test_open_loop_accepts_only_history(self):
        from visual_lab.evaluate import predict
        result=predict(self.v[:,:4],self.model,self.encoder,self.a)
        np.testing.assert_array_equal(result,predict(self.v,self.model,self.encoder,self.a))

    def test_invalid_observation_is_not_truth_filled(self):
        from visual_lab.evaluate import predict
        invalid=self.v.clone()
        invalid[0,1,0,0]=float("nan")
        with self.assertRaises(ValueError):
            predict(invalid,self.model,self.encoder,self.a)

    def test_internal_impulses_conserve_linear_momentum(self):
        from visual_lab.dynamics import ballistic
        s=torch.zeros(2,4,6)
        s[:,:,0]=torch.tensor([-.034,.034,.13,-.14])
        s[:,0,2]=.6
        with torch.no_grad():
            change=self.model(s,self.a)-ballistic(s)
        self.assertGreater(float(change[...,2].abs().max()),.01)
        torch.testing.assert_close((change[...,2:4]*self.a[...,3:4]).sum(1),torch.zeros(2,2),
                                   atol=1e-6,rtol=0)

    def test_mixed_shapes_and_materials(self):
        from visual_lab.physx import sample
        s,a=sample(918,100)
        self.assertEqual(s.shape,(100,4,6))
        self.assertTrue(np.all(np.ptp(a[:,:,3],axis=1)>0))
        self.assertTrue(np.all(a[:,:,0].sum(1)==2))
