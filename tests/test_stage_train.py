"""V75 training boundaries, independent return checks and policy cost projection."""
import unittest
from dataclasses import replace

import numpy as np

from stage_lab import learn,policy_audit,train


class StageTraining(unittest.TestCase):
    def test_seed_includes_only_historical_data(self):
        log = train.read(train.DEST/'seed/training.json')
        self.assertEqual((log['replay'],log['fresh'],log['before']['rows']),(1888,0,381))
        self.assertEqual(log['preferences']['pairs'],56)
        self.assertEqual(len(log['inputs']),864)
        self.assertFalse(any(k.startswith('stage/') or '/ablate/' in k or '/shadow/' in k
                             or '/qualify/' in k for k in log['inputs']))
        latest = {f'cycle/paired/{s}/full-{i:03d}' for s in train.archive.SCENES for i in range(27)}
        self.assertEqual({k for k in log['inputs'] if k.startswith('cycle/paired/')},latest)
        net = learn.load(train.DEST/'seed')
        for k,v in net.items():
            self.assertEqual(v.shape,learn.SHAPES[k])
            self.assertFalse(v.flags.writeable)

    def test_v72_last_push_uses_recorded_outcome(self):
        # This is a four-push episode. The fourth decision receives the terminal reward.
        file = train.ROOT.parent/'cycle/paired/high/full-012'
        rows,passed,breach = train.returns.read_trial(file,{})
        self.assertTrue(passed)
        self.assertFalse(breach)
        self.assertEqual([r.stroke for r in rows],[1,2,3])
        with np.load(file.with_suffix('.npz'),allow_pickle=False) as data:
            error = np.linalg.norm(data['state'][data['ticks'],0,:2].astype(float)-data['goal'],axis=1)
        reward = .18*np.clip((error[:-1]-error[1:])/.060,-1.,1.)-.035
        reward[-1] += 1.
        for row in rows:
            value = sum(r*.94**k for k,r in enumerate(reward[row.stroke:]))
            self.assertAlmostEqual(row.target,value,9)

    def test_offline_control_changes_the_policy_update(self):
        rng = np.random.default_rng(75)
        x = rng.normal(size=(3,35))
        model = train.critic.initialize()
        fresh = train.critic.Decision(x,1,.7,np.array([.65,.15,.2]),'trial',3,True)
        old = replace(fresh,behavior=np.empty(0))
        a,b = [train.critic.gradient(model,model,[r],[]) for r in (fresh,old)]
        np.testing.assert_allclose(a['v'][:,[0,2]],b['v'][:,[0,2]])
        self.assertFalse(np.allclose(a['v'][:,1],b['v'][:,1]))
        np.testing.assert_array_equal(fresh.behavior,[.65,.15,.2])

    def test_update_lineage_and_behavior_control(self):
        prior = train.read(train.DEST/'seed/training.json')
        control = train.read(train.DEST/'behavior_control.json')
        expected = set(prior['inputs'])
        for stage in ('round1','round2'):
            report = train.read(train.DEST/stage/'training.json')
            expected.update(f'stage/{stage}/{s}/explore-{i:03d}' for s in ('low','high') for i in range(8))
            self.assertEqual(expected,set(report['inputs']))
            self.assertEqual(report['details']['warm_start'],prior['hashes']['weights'])
            self.assertEqual(report['before'],prior['deployed'])
            self.assertEqual(control[stage]['incoming'],prior['hashes']['weights'])
            self.assertEqual(control[stage]['logged']['metrics'],report['candidate'])
            for name in ('logged','offline'):
                row = control[stage][name]
                self.assertEqual(row['rollback'],train.paired.rollback(report['before'],row['metrics']))
            prior = report

    def test_only_exploration_may_enter_online_learning(self):
        for block in ('seed','paired','qualify','ablate','shadow'):
            with self.assertRaises(ValueError):
                train.exploration(block,{})

    def test_projection_keeps_world_and_stage_fees_without_editing_the_record(self):
        point = dict(path=[[[.01,.0]]],unrotated=[[[.02,.0]]],world_cost_m=-.0086,
                     stage_cost_m=.007,fork_cost_m=0.)
        plan = dict(horizon=dict(finalists=[point]))
        project = policy_audit.project
        actual = project(plan,np.zeros(2))['horizon']['finalists'][0]
        self.assertAlmostEqual(actual['fork_cost_m'],-.0016)
        self.assertEqual(point['fork_cost_m'],0.)
        for invalid in (np.nan,.0251,-.026):
            point['stage_cost_m'] = invalid
            with self.assertRaises(ValueError):
                project(plan,np.zeros(2))


if __name__=='__main__':
    unittest.main()
