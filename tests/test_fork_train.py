"""Check V67 teacher gradients, split boundaries and physical branch labels."""
import unittest

import numpy as np

from fork_lab import branch,learn,train


class ForkLearning(unittest.TestCase):
    def test_distillation_matches_objective_for_different_pool_sizes(self):
        rng = np.random.default_rng(67)
        teacher = train.old.initialize()
        rows = [train.old.Decision(rng.normal(size=(n,35)),0,.2,np.empty(0),'test',3,False)
                for n in (1,2,6)]
        for g in train.anchored(teacher,teacher,rows).values():
            np.testing.assert_array_equal(g,np.zeros_like(g))
        student = {k:v+rng.normal(scale=.08,size=v.shape) for k,v in teacher.items()}
        def loss():
            total = 0.
            for r in rows:
                a,b = [learn.forward(model,r.x)[1] for model in (teacher,student)]
                q = np.exp(a[:,1]-np.logaddexp.reduce(a[:,1]))
                total += train.ANCHOR['policy']*(np.logaddexp.reduce(b[:,1])-q@b[:,1])
                total += .5*train.ANCHOR['value']*np.mean((a[:,0]-b[:,0])**2)
                target = learn.sigmoid(a[:,2])
                total += train.ANCHOR['reach']*np.mean(np.logaddexp(0.,b[:,2])-target*b[:,2])
            return total/len(rows)
        derivative = train.anchored(student,teacher,rows)
        for key,idx in [('w',(9,7)),('b',12),('v',(5,0)),('v',(4,1)),('v',(9,2)),('c',2)]:
            x,eps = student[key][idx],1.e-6
            student[key][idx] = x+eps
            plus = loss()
            student[key][idx] = x-eps
            minus = loss()
            student[key][idx] = x
            self.assertAlmostEqual((plus-minus)/(2*eps),derivative[key][idx],8)

    def test_v65_branch_labels_use_the_affected_push_once(self):
        replay = []
        for split in branch.DESIGN:
            for i,push in branch.DESIGN[split]:
                self.assertLess(i,train.CUT)
                rows,ok,_ = train.base.read_trial(branch.source(split,i),{})
                self.assertFalse(ok)
                replay.append(train.old.label(rows[push-2],ok))
        archive = {}
        pairs,info = train.branches(archive,replay)
        self.assertEqual((len(pairs),len(archive)),(13,26))
        for parent,(a,b),entry in zip(replay,pairs,info,strict=True):
            self.assertIs(a.x,parent.x)
            self.assertIs(b.x,parent.x)
            self.assertEqual(a.selected,parent.selected)
            self.assertNotEqual(a.selected,b.selected)
            self.assertEqual((a.stroke,b.stroke),(3,3))
            self.assertEqual(a.target,entry['factual']['target'])
            self.assertEqual(b.target,entry['alternative']['target'])
            self.assertFalse(a.success or b.success)
            self.assertNotEqual(a.target,b.target)

    def test_exclude_held_and_unseen_layouts(self):
        log = train.read(train.DEST/'seed/training.json')
        self.assertEqual((log['replay'],log['before']['rows']),(1316,269))
        self.assertEqual(log['preferences']['pairs'],27)
        self.assertFalse(any(path.startswith('fork/') for path in log['inputs']))
        self.assertFalse(any('/ablate/' in path or '/shadow/' in path for path in log['inputs']))
        for stage in ('seed','qualify','ablate','paired','shadow'):
            with self.assertRaises(ValueError):
                train.exploration(stage,{})

    def test_adaptation_sources_and_counterfactual_guard(self):
        seed = train.read(train.DEST/'seed/training.json')
        control = train.read(train.DEST/'distillation.json')
        expected = set(seed['inputs'])
        expected.update(f'fork/branches/{s}/{m}-{i:03d}'
                        for s in branch.DESIGN for i,_ in branch.DESIGN[s] for m in branch.MODES)
        prev = seed
        for stage in ('round1','round2'):
            report = train.read(train.DEST/stage/'training.json')
            expected.update(f'fork/{stage}/{s}/explore-{i:03d}' for s in ('low','high') for i in range(8))
            self.assertEqual(set(report['inputs']),expected)
            self.assertEqual(report['details']['warm_start'],prev['hashes']['weights'])
            self.assertEqual(report['before'],prev['deployed'])
            self.assertEqual(control[stage]['warm_start'],prev['hashes']['weights'])
            self.assertEqual(control[stage]['retained_objective']['held'],report['candidate'])
            for name in ('retained_objective','without_distillation'):
                record = control[stage][name]
                self.assertEqual(record['rollback'],train.old.rollback(report['before'],record['held']))
            prev = report

    def test_seed_weights_cannot_be_mutated_in_place(self):
        model = learn.load(train.DEST/'seed')
        frozen = {k:v.copy() for k,v in model.items()}
        with self.assertRaises(ValueError):
            model['w'][0,0] += .1
        for k,param in model.items():
            np.testing.assert_array_equal(frozen[k],param)


if __name__=='__main__':
    unittest.main()
