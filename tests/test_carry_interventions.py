import unittest
from carry_lab import branches as b


class ThirdPush(unittest.TestCase):
    def test_repeated_layout_order(self):
        for split in b.FAMILIES:
            jobs = b.jobs(split)
            ids = b.schedule(split)
            self.assertEqual(ids,sorted(set(ids)))
            self.assertEqual([j for j,k in jobs if k],ids)
            for i,case in enumerate(ids):
                self.assertEqual(b.order(i,case,0),list(reversed(b.order(i+len(ids),case,1))))

    def test_partition(self):
        opaque = [(s,i) for s in b.FAMILIES for i in b.schedule(s)]
        self.assertEqual(len(set(opaque)),76)
        self.assertEqual(sum(len(b.jobs(s)) for s in b.FAMILIES),152)
        with self.assertRaises(ValueError):
            b.schedule("unknown")

    def test_uses_real_alternative(self):
        for s in b.FAMILIES:
            for i in b.schedule(s):
                plan = b.read(b.old.ROOT/'paired'/s/f'full-{i:03d}.json')['plans'][2]
                first,other = b.options(plan)
                self.assertNotEqual(first,other)
                self.assertFalse(plan['descent128']['rows'][other]['blocked'])
                pool = plan['horizon']['finalists']
                self.assertEqual(pool[first]['body'],pool[other]['body'])

    def test_intermediate_breach_and_signed_goal(self):
        import numpy as np
        from carry_lab.interventions import motion
        x = np.zeros((9,3,13))
        x[4,2,1] = .022
        x[5,0,:2] = [.08,.005]
        x[8,0,:2] = [.103,-.002]  # final withdrawal after last stroke
        rows = motion(dict(goal=np.array([.1,0.]),ticks=[0,1,2,5,7],state=x),2)
        self.assertEqual([r['push'] for r in rows],[3,4])
        self.assertEqual(rows[-1]['tick'],8)
        np.testing.assert_allclose([[r['along_mm'],r['side_mm'],r['peak_mm']] for r in rows],
                                   [[20.,-5.,22.],[-3.,2.,22.]])
