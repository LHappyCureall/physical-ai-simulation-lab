import unittest
import numpy as np
from regain_lab import side,side_fit
from reach_lab import contact


class Lateral(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((3,7))
        self.state[:,6] = 1.
        self.state[:,:2] = [[.49,.013],[.61,.095],[.61,-.095]]
        self.origin = self.state.copy()
        self.origin[0,:2] = [.43,0.]
        self.goal = np.array([.52,0.])
        self.args = (self.state,self.origin,self.goal,.32)
        self.geom = contact.frame(self.state,[np.zeros((1,2))]*3)

    def test_activation(self):
        self.assertTrue(side.active(*self.args[:3],3))
        self.assertFalse(side.active(*self.args[:3],4))
        self.state[1,1] -= .022
        self.assertFalse(side.active(*self.args[:3],2))

    def test_model_frame(self):
        w = dict(beta=np.zeros((44,2)),limit=1.,inverse=np.zeros((44,44)))
        w['beta'][0] = [22.,-4.]
        cmd = np.array([[.45,0.,.511,0.,.42],[.49,-.032,.49,.027,.41]])
        g,d,r = side.forecast(w,*self.args,cmd)
        np.testing.assert_allclose(d,[30.,-13.])
        np.testing.assert_allclose(g,[[8.,-9.],[26.,-35.]])
        self.assertTrue(np.all(r==0.))
        proposals = side.propose(w,*self.args,self.geom)
        self.assertGreater(len(proposals),0)
        self.assertLessEqual(len(proposals),2)
        self.assertTrue(contact.screen(self.geom,np.array(proposals)).all())
        w['inverse'] = np.eye(44)
        self.assertFalse(side.propose(w,*self.args,self.geom))

    def test_bounds(self):
        options = [dict(body=j,commands=[[.45,0.,.50,0.,.42]]) for j in [0,2]]
        a,b = side.assess(side.load(),*self.args,options)
        self.assertTrue(0.<=a['fee_m']<=.002)
        self.assertFalse(b)
        with self.assertRaises(ValueError):
            side.features(*self.args,np.zeros((1,5)))
