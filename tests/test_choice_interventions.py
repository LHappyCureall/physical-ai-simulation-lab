import unittest
from choice_lab import branches as b


class ThirdPush(unittest.TestCase):
    def test_repeated_layout_order(self):
        for split in b.FAMILIES:
            jobs = b.jobs(split)
            ids = b.schedule(split)
            self.assertEqual(ids,sorted(set(ids)))
            self.assertEqual([j for j,k in jobs if k],ids[:4])
            for i,case in enumerate(ids[:4]):
                self.assertEqual(b.order(i,case,0),list(reversed(b.order(i+len(ids),case,1))))

    def test_partition(self):
        opaque = [(s,i) for s in b.FAMILIES for i in b.schedule(s)]
        self.assertEqual(len(set(opaque)),71)
        self.assertEqual(sum(len(b.jobs(s)) for s in b.FAMILIES),87)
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
