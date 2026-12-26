"""V83 policy gradient, retention and executed failure archive checks."""
from copy import deepcopy
import unittest

import numpy as np

from bound_lab import branch, learn, robot, train
from pose_lab.audit import read


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.source = learn.load(robot.SEED)

    def test_risk_prefers_lower_tail_and_different_direction(self):
        original = dict(commands=[[0.,0.,1.,0.,.4]],peak_mm=4.,value=.1,reach=.3,
                        raw_peaks_mm=[[4.],[2.],[3.]],guard_cost_m=.002,feasible=True,cost_m=.004)
        turn = dict(original,commands=[[0.,0.,0.,1.,.4]])
        danger = dict(turn,raw_peaks_mm=[[18.],[20.],[0.]])
        self.assertGreater(branch.variation(original,turn)['score'],
                           branch.variation(original,danger)['score'])
        self.assertGreater(branch.variation(original,turn)['score'],
                           branch.variation(original,original)['score'])
        self.assertEqual(branch.choose(dict(commands=original['commands'],horizon=dict(
            selected=0,finalists=[original,danger,dict(turn,feasible=False),turn]))),3)

    def test_gradient_matches_centered_clip(self):
        rng = np.random.default_rng(83015)
        net = {k:v.copy() for k,v in self.source.items()}
        x = rng.normal(size=(3,net['w'].shape[0]))
        panels = [train.Panel(x,np.array([.4,1.1,.3]),(0,2),np.array([-.2,.8])),
                  train.Panel(x*.15,np.array([2.,8.,3.]),(2,1),np.array([.5,-.1]))]
        loss,g = train.reward_loss(net,panels)
        self.assertTrue(np.isfinite(loss))
        for k,v in net.items():
            d = rng.normal(size=v.shape)
            epsilon = 1.e-6
            plus = train.reward_loss(dict(net,**{k:v+epsilon*d}),panels)[0]
            minus = train.reward_loss(dict(net,**{k:v-epsilon*d}),panels)[0]
            self.assertAlmostEqual((plus-minus)/(2.*epsilon),np.sum(d*g[k]),places=6)

    def test_offline_cost_equals_recorded(self):
        for s in branch.DESIGN:
            for spec in branch.schedule(s)['cases']:
                i = spec['case']
                self.assertLess(i,train.archive.CUT)
                p = branch.source(s,i)
                log = read(p.with_suffix('.json'))
                pool = log['plans'][3]['horizon']['finalists']
                valid = [j for j,r in enumerate(pool) if r['feasible']]
                rows,ok,breach = train.base.read_trial(p,{})
                self.assertFalse(ok or breach)
                a,b = rows[2],deepcopy(rows[2])
                b.selected = valid.index(spec['alternative'])
                panel = train.make_panel(self.source,pool,a,b)
                credit,_ = train.benefit(learn.predict(self.source,panel.x))
                move_cost = []
                with np.load(p.with_suffix('.npz'),allow_pickle=False) as z:
                    goal = z['goal']
                for j in valid:
                    r = pool[j]
                    miss = np.linalg.norm(np.asarray(r['path'][-1][0][:2])-goal)
                    strong = len(r['path'])==2 and r['predicted_hit_mass']>=.50 and miss<=.010
                    offset = (3. if strong else 15.)*.30 if r['body'] else 0.
                    move_cost.append(offset-1000*sum(r[k] for k in
                                     ('budget_cost_m','reach_cost_m','policy_cost_delta_m')))
                np.testing.assert_allclose(credit,move_cost,atol=1.e-6)
                self.assertEqual(int((panel.fixed-credit).argmin()),a.selected)

    def test_retention_checks_each_cohort(self):
        metrics = dict.fromkeys(train.critic.LIMITS,.2)
        record = dict(history=metrics.copy(),v80=metrics.copy(),old_return=.4,expected_return=.3)
        self.assertEqual(train.rollback(record,record),[])
        for name in ('v80','history'):
            after = deepcopy(record)
            after[name]['late_brier'] += .03
            self.assertEqual(train.rollback(record,after),[name+'.late_brier'])
        for name in ('old_return','expected_return'):
            self.assertEqual(train.rollback(record,dict(record,**{name:.1})),[name])

    def test_restored_empty_servo_prefix_and_missing_frame(self):
        from budget_lab.branch_score import verify_prefix
        stem = robot.ROOT/'branches/west/alternative-015'
        with np.load(branch.source('west',15).with_suffix('.npz'),allow_pickle=False) as parent:
            src = dict(parent)
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as archive:
            z = dict(archive)
        log = read(stem.with_suffix('.json'))
        self.assertEqual(len(z['servo_ticks']),0)
        verify_prefix(src,z,3,log)
        # A single genuine prefix frame must still be required.
        src['servo_ticks'][0] = int(src['ticks'][3])-1
        with self.assertRaises(AssertionError):
            verify_prefix(src,z,3,log)

    def test_v80_replay_recovers_logged_policy(self):
        from bound_lab.policy_audit import project
        from fork_lab.policy_audit import trial
        models = dict.fromkeys(('seed','round1','round2'),self.source)
        layout = robot.v80.protocol('paired')[2]('low')[0]
        rows = trial(branch.source('low',0),'low',0,models,layout,project=project)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row['command']['seed'],row['command']['round2'])
