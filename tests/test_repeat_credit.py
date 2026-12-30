"""V148 offline policy, matching and attribution."""
import unittest

import numpy as np

from brake_lab import utility
from pose_lab.audit import read
from repeat_lab import credit, credit_fit as fit


class Credit(unittest.TestCase):
    def test_terminal_and_bootstrap(self):
        result = fit.backup(8.,20.,[.3,.4])
        expected = 1.-.08-.02
        self.assertAlmostEqual(result[-1],expected)
        self.assertAlmostEqual(result[0],-.02+.95*(.2*.4+.8*expected))
        fail = fit.backup(8.,20.0001,[.3,.4])
        self.assertAlmostEqual(fail[-1],-.08-.02-fit.DUAL)
        self.assertLess(fail[0],result[0])

    def test_bad_return(self):
        for a in ([],[1.]*5,[np.nan]):
            with self.assertRaises(ValueError):
                fit.backup(1.,1.,a)

    def test_divergent_suffix_matters(self):
        a = fit.backup(7.,14.,[0.,0.,.3])
        b = fit.backup(7.,14.,[0.,0.,.7])
        self.assertGreater(b[0],a[0])
        self.assertEqual(a[-1],b[-1])

    def test_actor_gradient(self):
        rng = np.random.default_rng(511)
        x,y,w = rng.normal(size=(7,3,credit.N)),rng.normal(size=(7,3)),rng.normal(size=credit.N)*.15
        _,expected = fit.objective(w,x,y)
        diff = [(fit.objective(w+d,x,y)[0]-fit.objective(w-d,x,y)[0])/2.e-5
                for d in np.eye(credit.N)*1.e-5]
        np.testing.assert_allclose(diff,expected,atol=1.e-7)

    def test_relative_and_bounded(self):
        x = np.zeros((4,65))
        x[:,0] = 4.
        x[:,29] = [.035,.065,.080,.110]
        x[-1,27] = 1.
        old = utility.load()
        rows = credit.values(credit.load(),old,x)
        self.assertTrue(any(abs(row['credit']['update'])>1.e-6 for row in rows))
        self.assertEqual(rows[-1]['credit']['update'],0.)
        for r,b in zip(rows,utility.values(old,x)):
            self.assertLessEqual(abs(r['credit']['update']),credit.LIMIT+1.e-12)
            self.assertEqual(utility.charge(r,True),utility.charge(b))
        self.assertEqual(credit.values(credit.load(),old,x[:1])[0]['credit']['update'],0.)

    def test_no_overlap(self):
        sample = dict(key='a',holdout=False)
        with self.assertRaises(ValueError):
            fit.train([sample],[dict(sample,holdout=True)])

    def test_receipt(self):
        r = read(fit.REPORT)
        self.assertEqual(r['fit']['groups'],16)
        self.assertGreater(r['fit']['after'],r['fit']['before'])
        self.assertEqual(r['train_forks']['episodes'],48)
        self.assertEqual(r['holdout']['episodes'],12)
        self.assertEqual(r['train']['layouts']+r['validation']['layouts'],108)
        self.assertFalse({g['key'] for g in r['train_forks']['forks']}&
                         {g['key'] for g in r['holdout']['forks']})
        self.assertTrue(all('repeat/' not in path for path in r['inputs']))
