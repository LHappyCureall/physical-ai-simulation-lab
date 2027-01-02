import unittest
from tools.regain_priority import preferred,order


class Priority(unittest.TestCase):
    def test_preserves_vetoes(self):
        command = [.4,0.,.46,.01,.39]
        info = dict(topup=dict(confirmed=True,commands=[command]),added=[command])
        finalist = dict(feasible=True,body=0,commands=[command])
        row = dict(blocked=False,total_m=.001)
        p = dict(regain=info,horizon=dict(finalists=[finalist]),descent128=dict(rows=[row]))
        self.assertEqual(preferred(p),0)
        for item,k,v in [(row,'blocked',True),(info,'added',[]),(info['topup'],'confirmed',False),
                         (finalist,'body',1),(finalist,'feasible',False)]:
            before = item[k]
            item[k] = v
            self.assertIsNone(preferred(p))
            item[k] = before

    def test_reverse_repeat(self):
        records = list(order(['first','second']))
        self.assertEqual([r[0] for r in records],[0,1,3,2,4,5,7,6])
        self.assertEqual([r[3] for r in records],[0,1,1,0]*2)
