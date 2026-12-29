import unittest
import numpy as np
from phase_lab import safe, safe_fit


class ConstrainedPolicy(unittest.TestCase):
    def test_unavailable_and_dual_monotonic(self):
        q = np.array([[1.,1.,2.],[.8,.9,3.]])
        cost = np.array([[.9,.1,.2],[.4,.05,.1]])
        ok = np.array([[1,1,0],[1,1,0]],dtype=bool)
        base = safe.improve(q,cost,0.,ok)
        after = safe.improve(q,cost,1.5,ok)
        self.assertTrue(np.all(after[:,2]==0.))
        np.testing.assert_allclose(after.sum(1),1.)
        self.assertTrue(np.all((cost*after).sum(1)<(cost*base).sum(1)))
        with self.assertRaises(ValueError):
            safe.improve(q,cost,1.,~np.ones_like(ok))

    def test_guard(self):
        r = dict(gain=-1.,dual=2.,prob=.7)
        self.assertEqual(safe.charge(r),.010)
        self.assertEqual(safe.charge(r,True),0.)
        with self.assertRaises(ValueError):
            safe.charge(dict(r,prob=1.1))

    def test_layout_partition(self):
        report = safe_fit.read(safe.ROOT/'fit.json')
        self.assertEqual(report['weights'],safe_fit.digest(safe.MODEL))
        self.assertTrue(report['retained'])
        self.assertEqual(sum(r['added'] for r in report['rounds']),report['counts']['train'])
        self.assertFalse(any(f.startswith('phase/') for f in report['inputs']))

    def test_consistent_batch(self):
        net = safe.load()
        x = net['mean'][None,:]+np.array([0.,.15,.3])[:,None]*net['scale']
        vals = safe.values(net,x)
        for j in range(3):
            for val,test in zip(vals,safe.values(net,x[j:j+1])):
                self.assertAlmostEqual(val[j],test[0])
        self.assertTrue(np.all((vals[1]>=0.) & (vals[1]<=1.)))
