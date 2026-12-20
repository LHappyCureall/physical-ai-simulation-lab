"""Small, fixed CPU checks for V69–72 and optional CUDA parity."""
import unittest
import numpy as np

from cycle_lab import robot,promotion
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None,'V69 needs PyTorch')
class WorldTests(unittest.TestCase):
    def setUp(self):
        from cycle_lab import world
        self.world = world
        self.net = world.load()
        with np.load(robot.WORLD.parent/'windows.npz',allow_pickle=False) as z:
            k = np.flatnonzero(z['h']==4)[0]
            self.s,self.u,self.path,self.props = [z[n][k] for n in ('obs','commands','guide','props')]

    def test_contact_gradient(self):
        speed,lever,mu,m = (torch.tensor(v,dtype=torch.double,requires_grad=True)
                            for v in (.16,.022,.29,.21))
        law = torch.zeros(4,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(self.world.contact,(speed,lever,mu,m,law)))
        vn,vt,w = self.world.contact(speed,lever,mu,m,law)
        self.assertGreater(vn.item(),0.)
        self.assertLessEqual(abs(vt.item()),mu.item()*vn.item()+1.e-12)
        self.assertLess(w.item(),0.)

    def test_terminal_backprop(self):
        x = [torch.tensor(v[None],dtype=torch.double,requires_grad=True) for v in
             (self.s,self.u,self.path,self.props)]
        last = self.net(*x)[:,-1,6].sum()
        last.backward()
        for g in (self.net.law.grad,self.net.residual[0].weight.grad,x[1].grad[0,0]):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.norm().item(),1.e-10)

    def test_no_peeking_and_limits(self):
        a,b = self.world.batch(self.net,self.s,[self.u,self.u[:2]],[self.path,self.path[:2]],*self.props)
        short = self.world.apply(self.net,self.s,self.u[:2],self.path[:2],*self.props)
        for long,small,solo in zip(a,b,short):
            np.testing.assert_allclose(long[:2],small,atol=1.e-10)
            np.testing.assert_allclose(solo,small,atol=1.e-10)
        np.testing.assert_array_equal(a[0][:,1:],self.path[:,1:])
        np.testing.assert_allclose(np.linalg.norm(a[0][:,0,3:],axis=1),1.,atol=1.e-12)
        shift = a[0][:,0,:2]-self.path[:,0,:2]
        self.assertLessEqual(np.abs(shift).max(),.018)
        self.assertLessEqual(np.abs(np.diff(np.vstack(([0.,0.],shift)),axis=0)).max(),.010)
        self.assertLessEqual(abs(a[1]).max(),.55)

    def test_footprint_mask_and_reflection(self):
        from cycle_lab.footprint import aim
        def vec(data):
            return torch.tensor(data,dtype=torch.double)
        tiles = vec([[[-.02,.009],[.0,-.004],[np.nan,np.nan]]])
        heading = vec([.13]).requires_grad_()
        args = (vec([[1.,0.]]),vec([[0.,1.]]))
        pos = aim(tiles,heading,*args,vec([.008]))
        neg = aim(tiles*vec([1.,-1.]),-heading,*args,vec([-.008]))
        torch.testing.assert_close(pos[0],-neg[0])
        for a,b in zip(pos[1:],neg[1:]):
            torch.testing.assert_close(a,b)
        pos[0].sum().backward()
        self.assertGreater(abs(heading.grad.item()),1.e-6)

    def test_friction_screen(self):
        from cycle_lab.search import screen
        goal = self.path[-1,0,:2]
        baseline = screen(self.s,goal,self.u,.36,'cpu')
        self.assertEqual(baseline.shape,(4,))
        self.assertGreater(np.ptp(baseline),0.)
        if torch.cuda.is_available():
            np.testing.assert_allclose(baseline,screen(self.s,goal,self.u,.36,'cuda'),rtol=0.,atol=1.e-11)


class PromotionTests(unittest.TestCase):
    def test_all_calls_deadline_and_fallback(self):
        a = dict(trials=12,successes=5,breaches=2,early=0,executed=12,fifth=3,fifth_ms=80.,p95_ms=84.)
        b = dict(a,successes=9)
        self.assertEqual(promotion.decide(a,b,4,0)['active'],'full')
        self.assertEqual(promotion.decide(a,dict(b,p95_ms=100.),4,0)['active'],'v46')
        self.assertEqual(promotion.decide(a,dict(b,breaches=3),4,0)['active'],'v46')
        with self.assertRaises(ValueError):
            promotion.decide(a,b,3,0)
