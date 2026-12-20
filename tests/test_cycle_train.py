"""Check V71 two-arm rewards, gradients, retention and history boundaries."""
import unittest

import numpy as np

from cycle_lab import train,learn


def interventions():
    rng = np.random.default_rng(7101)
    pairs = []
    for i,(a,b) in enumerate(((.5,-.7),(-.2,.1),(-.3,-.3))):
        x = rng.normal(size=(2,35))
        pairs.append(tuple(train.critic.Decision(x,j,v,np.empty(0),str(i),3,v>0.)
                           for j,v in enumerate((a,b))))
    return pairs


class CycleTraining(unittest.TestCase):
    def test_exact_pair_gradient(self):
        teacher = train.critic.initialize()
        rng = np.random.default_rng(71)
        net = {k:z+rng.normal(scale=.07,size=z.shape) for k,z in teacher.items()}
        pairs = interventions()
        measured = np.array([a.target-b.target for a,b in pairs])
        def loss():
            z = train.paired_scores(net,pairs)[2]
            ref = train.paired_scores(teacher,pairs)[2]
            err = abs(z[:,0]-measured)
            huber = np.where(err>1.,err-.5,.5*err**2)
            return (-train.PAIR['reward']*train.pair_return(net,pairs)
                    +train.PAIR['contrast']*huber.mean()
                    +.5*train.PAIR['teacher']*np.mean(np.sum((z-ref)**2,axis=1)))
        deriv = train.paired_gradient(net,teacher,pairs)
        for k,i in [('w',(3,4)),('b',0),('v',(3,0)),('v',(2,1)),('v',(2,2)),('c',1)]:
            z,eps = net[k][i],1.e-6
            net[k][i] = z+eps
            plus = loss()
            net[k][i] = z-eps
            minus = loss()
            net[k][i] = z
            self.assertAlmostEqual(deriv[k][i],(plus-minus)/(2*eps),8)

    def test_reversing_arms_preserves_signal_and_improves_a_single_pair(self):
        net = train.critic.initialize()
        pair = interventions()[:1]
        a,b = pair[0]
        g = train.paired_gradient(net,None,pair)
        reverse = train.paired_gradient(net,None,[(b,a)])
        for k in g:
            np.testing.assert_allclose(g[k],reverse[k],rtol=0.,atol=1.e-12)
        updated = {k:v-.02*g[k] for k,v in net.items()}
        self.assertGreater(train.pair_return(updated,pair),train.pair_return(net,pair))
        self.assertAlmostEqual(train.pair_return(net,pair),train.pair_return(net,[(b,a)]))

    def test_all_guard_terms(self):
        before = {k:.05 for k in train.LIMITS}
        self.assertEqual(train.rollback(before,before),[])
        for key,tol in train.LIMITS.items():
            after = dict(before)
            after[key] += -.0001 if key=='pair_return' else tol+.0001
            self.assertEqual(train.rollback(before,after),[key])
            after[key] = np.nan
            with self.assertRaises(ValueError):
                train.rollback(before,after)

    def test_excludes_non_acquisition_layouts(self):
        for phase in ('seed','paired','ablate','qualify','branches','shadow'):
            with self.assertRaises(ValueError):
                train.exploration(phase,{})

    def test_world_cost_is_fixed_across_checkpoint_swaps(self):
        from cycle_lab.policy_audit import project
        row = dict(unrotated=[[[.030,0.]]],path=[[[.020,0.]]],fork_cost_m=0.,world_cost_m=-.0066,cost_m=.01)
        plan = dict(horizon=dict(finalists=[row]))
        goal = np.zeros(2)
        mapped = project(plan,goal)['horizon']['finalists'][0]
        self.assertEqual(mapped['fork_cost_m'],-.0066)
        self.assertEqual(row['fork_cost_m'],0.)
        self.assertEqual(mapped['path'],row['path'])
        row['world_cost_m'] = -.004
        with self.assertRaises(AssertionError):
            project(plan,goal)
        row['fork_cost_m'] = .003
        with self.assertRaises(ValueError):
            project(plan,goal)
        row.update(fork_cost_m=0.,world_cost_m=np.nan)
        with self.assertRaises(ValueError):
            project(plan,goal)

    def test_interventions_use_the_same_archived_state(self):
        from cycle_lab import branch
        replay = []
        for s,design in branch.DESIGN.items():
            for i,k in design:
                self.assertLess(i,train.past.CUT)
                rows,ok,_ = train.base.read_trial(branch.source(s,i),{})
                self.assertFalse(ok)
                replay.append(train.critic.label(rows[k-2],ok))
        files = {}
        pairs,details = train.branches(files,replay)
        self.assertEqual((len(pairs),len(files)),(16,32))
        for parent,(a,b),event in zip(replay,pairs,details,strict=True):
            self.assertIs(parent.x,a.x)
            self.assertIs(a.x,b.x)
            self.assertNotEqual(a.selected,b.selected)
            self.assertEqual((a.stroke,b.stroke),(3,3))
            self.assertEqual(a.target,event['factual']['target'])
            self.assertEqual(b.target,event['alternative']['target'])
        self.assertEqual(sum(a.success!=b.success for a,b in pairs),1)

    def test_recorded_acceptance_and_control_guard(self):
        prev = train.read(train.DEST/'seed/training.json')
        control = train.read(train.DEST/'pair_control.json')
        for stage in ('round1','round2'):
            report = train.read(train.DEST/stage/'training.json')
            self.assertEqual(report['details']['warm_start'],prev['hashes']['weights'])
            deployed = prev['hashes']['weights'] if report['rollback'] else report['hashes']['candidate']
            self.assertEqual(report['hashes']['weights'],deployed)
            self.assertFalse(any('/ablate/' in p or '/qualify/' in p or p.startswith('cycle/paired/')
                                 for p in report['inputs']))
            self.assertEqual(report['candidate'],control[stage]['paired_reward']['metrics'])
            for version in ('paired_reward','legacy_preference'):
                item = control[stage][version]
                self.assertEqual(train.rollback(report['before'],item['metrics']),item['rollback'])
            prev = report

    def test_seed_sources_and_interface(self):
        meta = train.read(train.DEST/'seed/training.json')
        self.assertEqual(meta['replay'],1601)
        self.assertEqual(meta['before']['rows'],327)
        self.assertEqual(meta['preferences']['pairs'],40)
        self.assertFalse(any(p.startswith('cycle/') or '/ablate/' in p or '/shadow/' in p
                             for p in meta['inputs']))
        latest = {f'fork/paired/{s}/full-{i:03d}' for s in train.past.SCENES for i in range(27)}
        self.assertEqual({p for p in meta['inputs'] if p.startswith('fork/paired/')},latest)
        net = learn.load(train.DEST/'seed')
        self.assertEqual(learn.predict(net,interventions()[0][0].x).shape,(2,3))


if __name__=='__main__':
    unittest.main()
