"""V87 physical eligibility, third/fourth policy gradients and V88 retention checks."""
from copy import deepcopy
import unittest

import numpy as np

from pose_lab.audit import read
from recovery_lab import branch,learn,policy_audit,robot,train


class RecoveryPolicy(unittest.TestCase):
    def setUp(self):
        self.source = learn.load(robot.SEED)

    def test_early_stops_only(self):
        pushes = []
        for split,cases in branch.DESIGN.items():
            self.assertEqual(branch.eligible(split),cases)
            for spec in branch.schedule(split)['cases']:
                log = read(branch.source(split,spec['case']).with_suffix('.json'))
                self.assertLess(spec['case'],train.archive.CUT)
                self.assertEqual(spec['push'],len(log['actions']))
                self.assertFalse(log['plans'][spec['push']]['commands'])
                pushes.append(spec['push'])
        self.assertEqual(sorted(pushes),[3]*2+[4]*11)

    def test_variable_cost_gradient(self):
        rng = np.random.default_rng(88031)
        net = self.source
        x = rng.normal(size=(3,net['w'].shape[0]))
        panels = [train.Panel(x,np.array([.4,1.1,.3]),(0,2),np.array([-.2,.9]),2),
                  train.Panel(x*.5,np.array([2.,8.,3.]),(2,1),np.array([.3,-1.]),3)]
        loss,g = train.reward_loss(net,panels)
        self.assertTrue(np.isfinite(loss))
        for k,v in net.items():
            d = rng.normal(size=v.shape)
            eps = 1.e-6
            plus = train.reward_loss(dict(net,**{k:v+eps*d}),panels)[0]
            minus = train.reward_loss(dict(net,**{k:v-eps*d}),panels)[0]
            self.assertAlmostEqual((plus-minus)/(2.*eps),np.sum(d*g[k]),places=6)

    def test_pre_stop_scores_reproduce_verified_costs(self):
        for split in branch.DESIGN:
            for spec in branch.schedule(split)['cases']:
                stem = branch.source(split,spec['case'])
                k = spec['fork_index']
                pool = read(stem.with_suffix('.json'))['plans'][k]['horizon']['finalists']
                valid = [j for j,q in enumerate(pool) if q['feasible']]
                rows,ok,breach = train.base.read_trial(stem,{})
                self.assertFalse(ok or breach)
                a,b = rows[k-1],deepcopy(rows[k-1])
                b.selected = valid.index(spec['alternative'])
                panel = train.make_panel(self.source,pool,a,b)
                credit,_ = train.benefit(learn.predict(self.source,panel.x),k)
                expected = []
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                    goal = z['goal']
                for j in valid:
                    row = pool[j]
                    miss = np.linalg.norm(np.asarray(row['path'][-1][0][:2])-goal)
                    strong = len(row['path'])==2 and row['predicted_hit_mass']>=.5 and miss<=.010
                    charge = .30*(3. if strong else 15.) if k==3 and row['body'] else 0.
                    expected.append(charge-1000*sum(row[f] for f in
                                    ('budget_cost_m','reach_cost_m','policy_cost_delta_m')))
                np.testing.assert_allclose(credit,expected,atol=1.e-6,rtol=0.)
                self.assertEqual(int((panel.fixed-credit).argmin()),a.selected)

    def test_retention_vetoes(self):
        record = {k:dict.fromkeys(train.critic.LIMITS,.2) for k in ('history','v80','v84')}
        record.update(old_return=.1,expected_return=.2)
        self.assertEqual(train.rollback(record,record),[])
        for cohort in ('history','v80','v84'):
            for name in train.critic.LIMITS:
                after = deepcopy(record)
                after[cohort][name] += .1
                self.assertEqual(train.rollback(record,after),[cohort+'.'+name])
        for name in ('expected_return','old_return'):
            self.assertEqual(train.rollback(record,dict(record,**{name:0.})),[name])
            with self.assertRaises(ValueError):
                train.rollback(record,dict(record,**{name:float('nan')}))

    def test_policy_swap_keeps_all_fixed_terms(self):
        keys = ('world_cost_m','stage_cost_m','drive_cost_m','guard_cost_m',
                'fork_cost_m','safety_cost_m','recovery_cost_m')
        row = {k:i*.001 for i,k in enumerate(keys)}
        plan = dict(horizon=dict(finalists=[row]))
        reduced = policy_audit.project(plan,None)['horizon']['finalists'][0]
        self.assertAlmostEqual(reduced['fork_cost_m'],sum(row.values()))
        self.assertAlmostEqual(row['fork_cost_m'],.004)
        row['safety_cost_m'] = float('inf')
        with self.assertRaises(ValueError):
            policy_audit.project(plan,None)

    def test_round_chain_and_cumulative_retention(self):
        d = read(train.DEST/'training.json')
        self.assertEqual([r['pairs'] for r in d['rounds']],[4,13])
        for stage in d['rounds']:
            self.assertEqual(train.rollback(stage['before'],stage['candidate']),stage['rollback'])
            selected = 'before' if stage['rollback'] else 'candidate'
            self.assertEqual(stage['deployed'],stage[selected])
        self.assertEqual(train.rollback(d['before'],d['deployed']),[])
        self.assertEqual(d['hashes']['weights'],train.digest(robot.MODEL))
        self.assertEqual(d['details']['teacher'],train.digest(robot.SEED))
        self.assertEqual(d['details']['physical'],train.digest(robot.ROOT/'branches/scores.json'))
        self.assertTrue(all(not key.startswith('recovery/') or key.startswith('recovery/branches/')
                            for key in d['inputs']))
