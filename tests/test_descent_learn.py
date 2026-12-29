"""V126. Matched physical interventions and bounded updates to the existing critic."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from descent_lab import branches,learn,learn_train,learn_audit
from guard_lab import early,early_data,early_train


def candidate(offset,feasible=True,tip=.0):
    return dict(commands=[[offset,.1,offset+.02,.1,.33]],path=[[[offset,.1]]],
                feasible=feasible,cost_m=.01,finish120=dict(tip=tip),
                early124=dict(fee_m=.002,breach=.10,peak_mm=15.,return_value=.2))


def example(i,k,arm,sign,wave):
    x = np.zeros(len(early.FIELDS))
    x[2] = sign
    return early_data.Example(('guard','low',i),wave,arm,k,x,np.array([0.,.0,float(sign)]))


def pairs(n,start):
    return [(example(i,2,'stay',-1.,4),example(i,2,'swap',1.,4)) for i in range(start,start+n)]


class TestDescentLearn(TestCase):
    def test_search_excludes_small_displacements_and_infeasible_contacts(self):
        pool = [candidate(.0),candidate(.0039),candidate(.080,False)]
        plan = dict(commands=pool[0]['commands'],horizon=dict(selected=0,finalists=pool))
        self.assertIsNone(branches.contrast(plan))
        pool.extend([candidate(.006,tip=.90),candidate(.006,tip=.00)])
        self.assertEqual(branches.contrast(plan)[1],4)
        pool[0]['feasible'] = False
        with self.assertRaisesRegex(ValueError,'executed'):
            branches.contrast(plan)

    def test_change_is_bounded_and_cannot_override_feasibility(self):
        pred = dict(breach=np.array([.01,.99]),peak_mm=np.array([5.,33.]),
                    return_value=np.array([1.,-1.]),advantage=np.array([.8,-.8]))
        for mode in ('full','nolearn'):
            pool = [candidate(.002,False),candidate(.010)]
            old = deepcopy(pool)
            with patch.object(early,'predict',return_value=pred):
                learn.price(pool,None,None,None,None,4,None,mode)
            for i,(a,b) in enumerate(zip(pool,old)):
                self.assertEqual(a['feasible'],b['feasible'])
                self.assertEqual(a['early124'],b['early124'])
                fee = (i*2.-1.)*.004 if mode=='full' else 0.
                self.assertAlmostEqual(a['learn128']['fee_m'],fee)
                self.assertAlmostEqual(a['cost_m'],b['cost_m']+fee)

    def test_no_policy_update_on_probe_or_terminal_pair(self):
        for remaining in (5,2,1):
            pool = [candidate(.03)]
            learn.price(pool,None,None,None,None,remaining,None,'full')
            self.assertEqual(pool,[candidate(.03)])

    def test_paired_gradient_including_saturated_costs(self):
        rng = np.random.default_rng(72)
        x = rng.normal(size=(8,4))
        actor = rng.normal(size=4)*.03
        fees = np.array([0.,1.,2.,2.,20.,-20.,8.,-8.])
        old = np.array([0.,2.,1.,2.,16.,-16.,0.,0.])
        rewards = rng.normal(size=(4,2))
        def loss(a):
            return learn_train.paired_loss(a,x,fees,old,rewards)
        value,gradient,p = loss(actor)
        np.testing.assert_allclose(p.sum(1),1.)
        self.assertAlmostEqual(value,-float((p*rewards).sum(1).mean()))
        eps = 1.e-6
        finite = [(loss(actor+d)[0]-loss(actor-d)[0])/(2.*eps) for d in np.eye(4)*eps]
        np.testing.assert_allclose(gradient,finite,rtol=1.e-6,atol=1.e-8)
        with self.assertRaisesRegex(ValueError,'measured'):
            learn_train.paired_loss(actor,x,fees,old,rewards[:-1])

    def test_three_arrivals_preserve_replay_and_move_toward_high_return(self):
        net = early_train.fresh()
        net['w'][:] = 0.
        prior,arrivals = pairs(4,0),pairs(6,4)
        guard = np.zeros((2,len(early.FIELDS)))
        updated,record = learn_train.policy(net,net,prior,arrivals,guard)
        self.assertEqual(len(record['rounds']),3)
        self.assertEqual(sorted(i for wave in record['rounds'] for i in wave['arrivals']),list(range(6)))
        self.assertGreater(record['after']['new']['expected'],record['before']['new']['expected'])
        self.assertGreater(updated['actor'][2],.0)
        self.assertTrue(np.all(net['actor']==0.))

    def test_reconstruct_before_camera_excluding_a_blocked_lower_cost_action(self):
        from guard_lab.score_protocol import fee
        proposals = [candidate(x) for x in (.0,.03,.06)]
        rows = [dict(fee_m=.001,blocked=j==2) for j in range(3)]
        prior = [dict(total_m=y) for y in (.010,.011,.008)]
        parent = {k:np.array([.0,.0,.0]) for k in early.OUTPUTS}
        updated = dict(parent,advantage=np.array([0.,1.,0.]))
        for i,f in enumerate(proposals):
            for source,name in [(parent,'early124'),(updated,'learn128')]:
                f[name] = {k:a[i] for k,a in source.items()}
            f['early124']['fee_m'] = fee(f['early124'])
            f['learn128']['fee_m'] = -.004 if i==1 else .0
            f['cost_m'] = prior[i]['total_m']+f['learn128']['fee_m']+.001
            rows[i]['total_m'] = f['cost_m']
            f['body'] = 0
        p = dict(descent128=dict(rows=rows,selected=None,proposed=1,prior=2),
                 horizon=dict(finalists=proposals,tandem=dict(rows=prior)))
        r = learn_audit.review(p,parent,updated,parent)
        self.assertIsNone(r['issued'])
        self.assertEqual(r['without_actor'],dict(index=0,queue=True,command=True))
        self.assertEqual(r['allowed'],2)
        p['descent128']['proposed'] = 2
        with self.assertRaisesRegex(ValueError,'comparison'):
            learn_audit.review(p,parent,updated,parent)

    def test_forbid_holdout_and_duplicate_interventions(self):
        net = early_train.fresh()
        guard = np.zeros((1,len(early.FIELDS)))
        for bad in [pairs(3,21),pairs(3,0)]:
            with self.assertRaisesRegex(ValueError,'intervention'):
                learn_train.policy(net,net,pairs(1,0),bad,guard)
        with self.assertRaisesRegex(ValueError,'Withheld'):
            learn_train.optimize(net,[example(24,3,'full',1.,4)],[],[])
