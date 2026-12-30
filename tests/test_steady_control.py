import unittest
from copy import deepcopy

import numpy as np
from steady_lab import criteria,planner,returns,returns_fit,robot,routing,replay


def gate(a,b,time=65):
    def record(v):
        return dict(success=v==1,breach=v<0,profile=[time])
    return [dict(v148=record(i),full=record(j)) for i,j in zip(a,b,strict=True)]


class Policy(unittest.TestCase):
    def test_qualification(self):
        base = [1,1,1,1,0,0]
        gain = [1,1,1,1,1,0]
        self.assertEqual(routing.qualify(gate(base,gain))['start'],'full')
        for other in (base,[1,1,1,0,1,1],[1,1,1,1,1,-1]):
            self.assertEqual(routing.qualify(gate(base,other))['start'],'v148')
        self.assertEqual(routing.qualify(gate(base,gain,80))['start'],'v148')
        with self.assertRaises(ValueError):
            routing.qualify(gate(base,gain)[:-1])

    def test_rollback_is_prospective(self):
        r = routing.Router('full')
        self.assertEqual(r.select(0),'full')
        with self.assertRaises(ValueError):
            r.select(1)
        r.observe(True,False)
        self.assertEqual(r.select(1),'full')
        r.observe(False,False)
        self.assertEqual(r.select(2),'v148')
        r.observe(True,False)
        self.assertEqual([a['rollback'] for a in r.rows],[False,True,False])
        self.assertEqual(r.active,'v148')
        with self.assertRaises(ValueError):
            r.observe(True,False)

    def test_separate_scene(self):
        a,b = routing.Router('full'),routing.Router('full')
        a.select(0)
        a.observe(False,True)
        self.assertEqual(a.select(1),'v148')
        self.assertEqual(b.select(0),'full')

    def test_value_uncertainty(self):
        x = np.zeros((3,65))
        x[:,0],x[:,1],x[:,26] = 4,.46,[.01,.06,.07]
        w = np.zeros((2,returns.MEMBERS,returns.D))
        w[0,:,2] = 1.
        old = [dict(target=t,gain=0.,prob=.1,dual=1.) for t in (True,True,False)]
        def gains():
            return np.array([r['gain'] for r in returns.update(w,x,deepcopy(old))])
        self.assertTrue(0.<gains()[1]<=.12)
        self.assertEqual(gains()[2],0.)
        x[:,0] = 2
        np.testing.assert_array_equal(gains(),0.)
        x[:,0],x[:,1] = 4,.2
        np.testing.assert_array_equal(gains(),0.)
        x[:,1] = .46
        w[0,:27,2] *= -1.
        np.testing.assert_array_equal(gains(),0.)
        self.assertNotEqual(returns.update(w,x,deepcopy(old),True)[1]['gain'],0.)

    def test_reject_mislabeled_holdout(self):
        with self.assertRaises(ValueError):
            returns_fit.data([dict(push=2,source=5,eligible=True,holdout=False)],2,False)

    def test_risk_preserves_collision_block(self):
        row = dict(blocked=True,fee_m=.004,phase=dict(peak_mm=19.,breach=.5),
                   reverse_prob=.9,prob=.3,moment_spread_deg=10.)
        liberal = deepcopy(row)
        for item,mode in ((row,'full'),(liberal,'unbounded')):
            planner.surcharge(item,13.,dict(vision_sigma_mm=.5),3,mode)
            self.assertTrue(item['blocked'])
        self.assertGreater(row['adaptive_m'],0.)
        self.assertLess(row['adaptive_m'],liberal['adaptive_m'])

    def test_dynamic_roster(self):
        modes = ['full','v148','v148']
        meta = dict(block='deploy',split='low',modes=['auto'],route=[dict(chosen=m) for m in modes],
                    recordings=[f'{m}-{i:03d}' for i,m in enumerate(modes)])
        entries = replay.roster(meta,'deploy','low')
        self.assertEqual(len(entries),3)
        meta['route'][0]['chosen']='v148'
        with self.assertRaises(ValueError):
            replay.roster(meta,'deploy','low')

    def test_promotion_is_fail_closed(self):
        def metrics(n):
            return dict(v148=dict(layouts=n,successes=n-2,breaches=0,p95_ms=70.),
                        full=dict(layouts=n,successes=n-1,breaches=0,p95_ms=70.))
        q,p = metrics(24),metrics(108)
        p['families'] = {s:metrics(27) for s in robot.FAMILIES}
        routes = {b:dict(scenes={s:dict(start='full',end='full') for s in robot.FAMILIES})
                  for b in ('deploy','paired')}
        def review(error):
            return criteria.review(q,p,24,36,error,12,routes)
        self.assertEqual(review(9.9)['default'],'full')
        self.assertEqual(review(10.)['default'],'v46')
        routes['deploy']['scenes']['west']['end']='v148'
        result = review(9.9)
        self.assertEqual(result['default'],'v46')
        self.assertEqual(result['scenes']['west'],'v46')
        self.assertEqual(result['scenes']['high'],'full')
