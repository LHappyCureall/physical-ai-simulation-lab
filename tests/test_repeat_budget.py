"""V148 screening keeps physical verification separate from surrogate lanes."""
import unittest

import numpy as np

from reach_lab import contact
from repeat_lab import budget


class Budget(unittest.TestCase):
    def test_width(self):
        x = np.array([[.44,0.],[.46,.070],[.55,-.09]])
        goal = np.array([.55,0.])
        self.assertEqual(budget.lanes(x,x,goal,2,.33,False),3)
        self.assertEqual(budget.lanes(x,x,goal,4,.33,False),5)
        self.assertEqual(budget.lanes(x,x,goal,3,.41,False),5)
        y = x.copy()
        y[1,1] = .056
        self.assertEqual(budget.lanes(y,y,goal,3,.33,False),3)
        self.assertEqual(budget.lanes(y,y,goal,3,.33,True),5)
        y[1,1] = .093
        self.assertEqual(budget.lanes(y,x,goal,3,.33,False),5)

    def test_narrow(self):
        pose = np.zeros((3,7))
        pose[:,6] = 1.
        pose[:,:2] = [[.44,0.],[.56,.05],[.61,-.10]]
        g = contact.frame(pose,[np.zeros((1,2))]*3)
        cmd = np.array([[.37,0.,.50,0.,.44],[.37,.005,.49,.005,.42]])
        args = (pose,pose,np.array([.56,0.]),g,.32,cmd,np.zeros(2,int))
        thin = budget.Narrow('cpu')
        thick = budget.Sweep('cpu')
        self.assertEqual(len(thin.gain),3)
        np.testing.assert_allclose(thin.rollout(*args)[:,3],thick.rollout(*args)[:,3],atol=1.e-12)

    def test_lookahead(self):
        end = [.5,0.]
        def item(n,valid,peak):
            return dict(feasible=valid,commands=[0]*n,peak_mm=peak,path=[[end]])
        self.assertTrue(budget.expand([item(2,False,21)],end))
        self.assertFalse(budget.expand([item(1,True,1)],end))
        self.assertTrue(budget.expand([item(2,True,17)],end))
        self.assertFalse(budget.expand([item(2,True,17)],[.6,0.]))
        self.assertFalse(budget.expand([item(2,True,18)],end))
