"""Permutation symmetry, portable checkpoint parity and hidden-property isolation."""
from pathlib import Path
import unittest
import numpy as np

from object_lab import model as m
from object_lab.planner import load_models, plan, posterior
from object_lab.protocol import arm_layout, robot
from unified_lab.shapes import catalog, offsets


class GraphModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]/'reference/objects'
        cls.w = load_models(cls.root/'model/weights.npz')

    def test_permutation_equivariance_and_rotations(self):
        rng = np.random.default_rng(18)
        for n in (2,3,5,8):
            s = rng.standard_normal((2,n,13))
            s[...,3:7] /= np.linalg.norm(s[...,3:7],axis=-1,keepdims=True)
            s[...,:3] *= .1
            f = rng.standard_normal((2,48,n,3)).astype('f')
            z = rng.standard_normal((2,n,8)).astype('f')
            layout = [offsets(catalog()[j]) for j in range(n)]
            p,r,e = m.forecast(s,f,layout,self.w,z)
            i = rng.permutation(n)
            p1,r1,e1 = m.forecast(s[:,i],f[:,:,i],[layout[j] for j in i],self.w,z[:,i])
            np.testing.assert_allclose(p1,p[:,:,i],atol=1.e-5)
            np.testing.assert_allclose(r1,r[:,:,i],atol=1.e-5)
            np.testing.assert_allclose(e1,e[:,:,i][:,:,:,i],atol=1.e-5)
            np.testing.assert_allclose(np.linalg.norm(p[...,3:],axis=-1),1.,atol=1.e-6)
            self.assertTrue((r>0).all() and (e.diagonal(axis1=2,axis2=3)==0).all())

    def test_paired_probes_and_prior(self):
        s,g,_ = robot('dev')[0]
        layout = arm_layout('dev')
        plans = [plan(s,g,3,self.w,layout,k,[]) for k in ('blind','fixed','active','risk')]
        for i in (0,2):
            np.testing.assert_equal(plans[i]['commands'],plans[i+1]['commands'])
        self.assertGreater(plans[2]['evaluated'],plans[0]['evaluated'])
        cmd = np.asarray(plans[0]['commands'][0])
        h = [(s,cmd,s,.09)]
        np.testing.assert_equal(posterior(h,layout,self.w,'blind'),0.)
        z = posterior(h,layout,self.w,'fixed')
        np.testing.assert_equal(z[:,1:],0.)
        self.assertGreater(np.linalg.norm(z[:,0]),0.)
        np.testing.assert_equal(posterior(h+h,layout,self.w,'fixed'),z)

    def test_active_edges_affect_motion(self):
        d = np.load(self.root/'training/val3.npz')
        z = m.identify(d['p'],self.w,3)
        args = (d['x'][:3,0],d['g'][:3],d['a'][:3],z[:3],d['u'][:3,:4],self.w)
        a = m.run(*args)[0]
        b = m.run(*args,graph=False)[0]
        self.assertGreater(np.max(abs(a-b)),1.e-4)
        d.close()

    def test_gru_graph_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Portable replay needs NumPy only')
        from object_lab.train import World, collate
        model = World()
        model.load_state_dict({k:torch.from_numpy(v) for k,v in self.w.items() if k!='gain'})
        for hand,key in enumerate(('val3','armval')):
            d = collate(self.root/'training',[key],'cpu')
            p = d['p'][:4]
            z = m.identify(p.numpy(),self.w,3)
            x = [d['x'][:4,0],d['g'][:4],d['a'][:4],torch.from_numpy(z),d['u'][:4,:10]]
            out = m.run(*[v.numpy() for v in x],self.w,hand)
            ratio = torch.from_numpy((m.TOOL if hand else m.FREE)[:3]/m.SCALE)
            ref = model(*x,d['edges'][:4],ratio,hand)
            for a,b in zip(out,ref):
                np.testing.assert_allclose(a,b.detach().numpy(),atol=4.e-5,rtol=1.e-5)
