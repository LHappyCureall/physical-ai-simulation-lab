"""Spatial impulse consistency, reachability and causal V74 recurrence."""
import unittest
import numpy as np
from stage_lab import backward,robot
try:
    import torch
except ImportError:
    torch = None


class GeometryTests(unittest.TestCase):
    def test_orbits_and_initial_separation(self):
        from scipy.spatial.transform import Rotation
        self.assertEqual(robot.independence()['v76'],120)
        for block in {**robot.BLOCKS,**robot.ADAPT,**robot.QUALIFY}:
            _,splits,layouts = robot.protocol(block)
            for s in splits:
                layout = robot.arm_layout(s,block)
                for q,goal,_ in layouts(s):
                    R = Rotation.from_quat(q[:,3:]).as_matrix()[:,:2,:2]
                    cells = [tile@r.T+p[:2] for tile,r,p in zip(layout,R,q)]
                    for i,j in ((0,1),(0,2),(1,2)):
                        axes = np.hstack((R[i],R[j]))
                        gap = np.abs((cells[i][:,None]-cells[j])@axes)
                        gap -= .013*(abs(R[i].T@axes).sum(0)+abs(R[j].T@axes).sum(0))
                        self.assertGreater(gap.max(-1).min(),0.)

    def test_clearance_and_focus(self):
        from reach_lab import contact
        from sequence_lab.actions import focus
        layout = robot.arm_layout('low')
        counts = [0,0]
        for q,g,_ in robot.protocol('paired')[2]('low')[:6]:
            frame = contact.frame(q,layout)
            a,b,labels = backward.propose(q,q,g,frame,layout,3)
            self.assertTrue(contact.screen(frame,a).all())
            for u,j in zip(b,labels):
                self.assertIn(j,(1,2))
                self.assertTrue(contact.screen(focus(frame,j),u[None])[0])
            counts[0]+=len(a)
            counts[1]+=len(b)
            self.assertTrue(0<=backward.lanes(q,g,layout)<=35)
        self.assertTrue(min(counts)>0)


@unittest.skipIf(torch is None,'Requires PyTorch')
class SpatialTests(unittest.TestCase):
    def setUp(self):
        from stage_lab import contact,world
        self.contact,self.world = contact,world
        self.tiles = torch.tensor(robot.arm_layout('low')[0][None],dtype=torch.double)
        self.count = torch.tensor([7.],dtype=torch.double)
        self.law = torch.zeros(4,dtype=torch.double,requires_grad=True)
        self.speed = torch.tensor([.23],dtype=torch.double,requires_grad=True)
        self.mu = torch.tensor([.33],dtype=torch.double,requires_grad=True)

    def geometry(self,law):
        def vec(x):
            return torch.tensor(x,dtype=torch.double)
        return self.contact.patch(self.tiles,self.count,vec([.24]),vec([[.8,.6]]),
                                  vec([[-.072,-.046]]),vec([.112]),law)

    def test_impulse_balance(self):
        r,n,w,inv = self.geometry(self.law)
        v,omega,L,j = self.contact.solve(r,n,w,inv,self.speed,self.mu,self.law)
        torch.testing.assert_close(torch.linalg.cross(r,j).sum(1),L)
        torch.testing.assert_close((inv@L[...,None]).squeeze(-1),omega)
        torch.testing.assert_close(v-j.sum(1),v.new_tensor([[0.,0.,-9.81/240]]))
        normal = (n*j).sum(-1)
        self.assertGreaterEqual(float(normal.detach().min()),-1.e-12)
        self.assertTrue(((j-normal[...,None]*n).norm(dim=-1)<=.33*normal+1.e-12).all())
        self.assertGreater(int((normal>1.e-6).sum()),2)
        self.assertTrue((omega.abs()>1.e-5).all())

    def test_derivative(self):
        def fn(law,mu,speed):
            return self.contact.solve(*self.geometry(law),speed,mu,law)[:3]
        self.assertTrue(torch.autograd.gradcheck(fn,(self.law,self.mu,self.speed),atol=2.e-5,rtol=2.e-4))

    def test_four_step_backward_and_mask(self):
        with np.load(robot.WORLD.parent/'windows.npz',allow_pickle=False) as z:
            idx = np.flatnonzero((z['h']==4)&(z['count']<7))[0]
            x = [torch.tensor(z[k][idx:idx+1],dtype=torch.double) for k in
                 ('obs','commands','guide','props','tiles','count')]
        net = self.world.load()
        x[1].requires_grad_(True)
        v = net(*x)
        v[0,-1,6].backward()
        for grad in (net.law.grad,net.response[0].weight.grad,x[1].grad[0,0]):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.norm()),1.e-12)
        x[4] = x[4][:,:int(x[5][0])]
        torch.testing.assert_close(net(*x),v)
        x[1],x[2] = x[1][:,:2],x[2][:,:2]
        torch.testing.assert_close(net(*x),v[:,:2])
        torch.testing.assert_close(v[:,:,2:6].norm(dim=-1),torch.ones_like(v[:,:,6]))
