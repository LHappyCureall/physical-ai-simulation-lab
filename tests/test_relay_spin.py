"""V90 Jacobian, symmetry, window isolation and drift regressions."""
import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None,'Requires PyTorch')
class ReversalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from relay_lab import fit, momentum, windows, world
        cls.fit,cls.world,cls.audit = fit,world,momentum
        cls.data,cls.masks = fit.dataset()
        cls.net = world.load()
        cls.old = world.load(world.prior.robot.WORLD)
        with np.load(windows.DIR/'windows.npz',allow_pickle=False) as z:
            cls.keys = z['key']
        mask = (cls.data['h']==4)&(cls.data['count']<7)
        cls.x = [cls.data[k][mask][:4] for k in windows.INPUTS]

    def test_no_layout_reuse(self):
        sets = [set(self.keys[self.masks[k]]) for k in ('train','calibration','hold')]
        self.assertTrue(all(sets))
        self.assertTrue(all(k.startswith('recovery/') for k in sets[2]))
        self.assertFalse(any(k.startswith('recovery/') for k in sets[0]|sets[1]))
        for j,a in enumerate(sets):
            for b in sets[j+1:]:
                self.assertTrue(a.isdisjoint(b))
        self.assertEqual(len(sets[2]),105)
        self.assertEqual(set.union(*sets),set(self.keys))

    def test_weighted_projection_jacobian(self):
        raw = torch.tensor([[1.,2.,0.]],dtype=torch.double,requires_grad=True)
        logits = torch.tensor([[0.,.3,-1.]],dtype=torch.double,requires_grad=True)
        project = self.world.project
        self.assertTrue(torch.autograd.gradcheck(project,(raw,logits)))
        fixed = project(raw,logits)
        torch.testing.assert_close(fixed[0,0]+fixed[0,1],fixed[0,2])
        torch.testing.assert_close(project(fixed,logits),fixed)
        torch.testing.assert_close(project(raw,logits*0.),raw.new_tensor([[0.,1.,1.]]))
        torch.testing.assert_close(project(raw,logits+1.),fixed)
        self.assertGreater(abs(float(fixed[0,0].detach())),.01)

    def test_head_parity_and_balance(self):
        with torch.no_grad():
            base,old = self.old(*self.x,details=True)
            signed,even,inertia,inc,spin = self.world.features(self.x,base,old)
            p,aux = self.net.evolve(base,(signed,even,inertia,inc,spin))
            _,mirror = self.net.evolve(-base,(-signed,even,inertia,-inc,-spin))
            torch.testing.assert_close(mirror['score'],aux['score'])
            torch.testing.assert_close(mirror['tail'],-aux['tail'])
            torch.testing.assert_close(mirror['inc'],-aux['inc'])
            x = aux['inc']
            self.assertLess(float((x[...,0]+x[...,1]-x[...,2]).abs().max()),1.e-14)
            torch.testing.assert_close(aux['tail'],p[...,9:10]+x[...,0].cumsum(-1))
            self.assertGreater(float((aux['raw']-x).abs().max()),1.e-8)

    def test_prefix_compatibility_and_gradients(self):
        x = [a.clone() for a in self.x]
        x[1].requires_grad_(True)
        y,aux = self.net(*x,details=True)
        torch.testing.assert_close(self.net.prior.state_dict(),self.old.state_dict(),rtol=0.,atol=0.)
        self.assertFalse(any(p.requires_grad for p in self.net.prior.parameters()))
        torch.testing.assert_close(y[...,:2],self.old(*x)[...,:2],rtol=0.,atol=0.)
        torch.testing.assert_close(y[...,2:6].norm(dim=-1),torch.ones_like(y[...,6]))
        self.assertTrue((y[...,6].abs()<=.54).all())
        for k in range(1,4):
            short,diag = self.net(x[0],x[1][:,:k],x[2][:,:k],*x[3:],details=True)
            torch.testing.assert_close(short,y[:,:k])
            torch.testing.assert_close(diag['score'],aux['score'][:,:k])
        y[0,-1,6].backward()
        for g in (x[1].grad[0,0],self.net.readout.weight.grad,self.net.gru.weight_hh_l0.grad):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(float(g.norm()),1.e-14)

    def test_tied_scores_and_strict_boundary(self):
        ap = self.audit.average_precision
        self.assertIsNone(ap(np.array([False]),np.array([0.])))
        y = np.array([False,True,True,False])
        self.assertAlmostEqual(ap(y,np.ones(4)),.5)
        self.assertAlmostEqual(ap(y,y.astype(float)),1.)
        a = torch.tensor([.0001,-.0001,.00005,.0001])
        b = torch.tensor([-.0001,-.0001,-.0001,.0])
        np.testing.assert_array_equal(self.fit.reverse(a,b).numpy(),[True,False,False,False])

    def test_early_stop_push_index(self):
        positions = self.audit.push_numbers
        self.assertEqual(positions(['a','a','b','c','a'],[3,2,1,1,1]),[2,3,2,2,4])
        with self.assertRaises(ValueError):
            positions(['a','a'],[1,1])

    def test_first_reversal_and_timing(self):
        peak = np.array([.1,.2,-.4,.05,-.05])
        tail = np.array([[-.05,-.1,.2],[-.1,-.2,-.3],[-.1,.05,.6],[-.2,-1.,-1.],[1.,.1,.3]])
        actual = self.audit.first_reversal(peak,tail)
        np.testing.assert_array_equal(actual,[2,1,3,0,0])
        matrix = self.audit.phases(actual,np.array([2,3,3,1,0]))
        self.assertEqual(matrix['correct_times'],2)
        self.assertEqual(matrix['hits'],3)
        self.assertEqual(matrix['false_alarm'],1)
        self.assertEqual(matrix['matrix'][1][3],1)

    def test_tile_padding_and_causal_gru(self):
        x = [a.clone() for a in self.x]
        with torch.no_grad():
            base,prior = self.old(*x,details=True)
            features = self.world.features(x,base,prior)
            padded = [a.clone() for a in x]
            padded[4][:,-1,:] = 1.
            for a,b in zip(features,self.world.features(padded,base,prior)):
                torch.testing.assert_close(a,b)
            _,regular = self.net.evolve(base,features)
            _,reset = self.net.evolve(base,features,history=False)
            self.assertEqual(tuple(regular['phase_logits'].shape),(len(x[0]),4,3))
            torch.testing.assert_close(regular['gate'][:,0],reset['gate'][:,0])
            self.assertGreater(float((regular['gate'][:,1:]-reset['gate'][:,1:]).norm()),1.e-9)
            _,no_event = self.net.evolve(base,features,event=False)
            delta = regular['raw']-no_event['raw']
            torch.testing.assert_close(delta[...,0]+delta[...,1],torch.zeros_like(delta[...,0]))
            torch.testing.assert_close(delta[...,2],torch.zeros_like(delta[...,2]))

    def test_component_switches(self):
        with torch.no_grad():
            base,old = self.old(*self.x,details=True)
            inputs = self.world.features(self.x,base,old)
            _,all_on = self.net.evolve(base,inputs)
            _,no_event = self.net.evolve(base,inputs,event=False)
            _,no_projection = self.net.evolve(base,inputs,balance=False)
        self.assertTrue((all_on['gate']>0.).all())
        self.assertTrue((no_event['gate']==0.).all())
        torch.testing.assert_close(no_projection['inc'],all_on['raw'])
        self.assertGreater(float((no_event['raw']-all_on['raw']).abs().max()),1.e-9)
        defect = all_on['raw'][...,0]+all_on['raw'][...,1]-all_on['raw'][...,2]
        self.assertGreater(float(defect.abs().max()),1.e-9)

    def test_variable_queue_batch(self):
        observed,u,paths,props,tiles,count = [v[0].numpy() for v in self.x]
        args = (*props,[tiles[:int(count)]])
        for net in (self.net,self.old):
            results = self.world.batch(net,observed,[u[:1],u[:3],u],[paths[:1],paths[:3],paths],*args)
            for k,(p,angle) in zip((1,3,4),results):
                single,d = self.world.apply(net,observed,u[:k],paths[:k],*args)
                np.testing.assert_allclose(p,single,rtol=0.,atol=1.e-10)
                np.testing.assert_allclose(d,angle,rtol=0.,atol=1.e-10)
                np.testing.assert_array_equal(p[:,1:],paths[:k,1:])
                np.testing.assert_array_equal(p[:,0,2],paths[:k,0,2])
