"""V79 interventions, split discipline, reward labels and independent cost projection."""
from unittest import TestCase,main

import numpy as np

from drive_lab import branch,branch_score,learn,policy_audit,train
from pose_lab.audit import read


class DriveTraining(TestCase):
    def test_all_eligible_misses_use_fitting_cases(self):
        self.assertEqual(branch_score.eligible(),branch.DESIGN)
        self.assertEqual(sum(map(len,branch.DESIGN.values())),20)
        for s,items in branch.DESIGN.items():
            spec = branch.schedule(s)
            self.assertEqual(len(items),len(spec['cases']))
            for row,(case,_) in zip(spec['cases'],items,strict=True):
                self.assertLess(case,22)
                self.assertEqual(row['fork_index'],3)
                self.assertNotEqual(row['selected'],row['alternative'])
                h = read(branch.source(s,case).with_suffix('.json'))['plans'][3]['horizon']
                a,b = [h['finalists'][row[k]] for k in ('selected','alternative')]
                self.assertNotEqual(a['commands'][0],b['commands'][0])
                self.assertTrue(a['feasible'] and b['feasible'])
                self.assertLessEqual(max(a['peak_mm'],b['peak_mm']),20.)

    def test_return_inputs_match_fresh_executions(self):
        returns = read(train.ROOT/'branches/returns.json')
        seed = read(train.DEST/'seed/training.json')
        replay = seed['details']['v79']
        self.assertEqual(len(replay),20)
        for archived,fit in zip(returns['cases'],replay,strict=True):
            self.assertEqual((archived['split'],archived['case']),(fit['split'],fit['case']))
            self.assertFalse(archived['archived']['predicted_hit'])
            for mode in branch.MODES:
                stem = train.ROOT/'branches'/fit['split']/f"{mode}-{fit['case']:03d}"
                actual = branch_score.finish(stem)
                self.assertEqual(actual,archived[mode])
                self.assertEqual(actual['realized'],fit[mode]['target'])
                self.assertEqual(actual['fourth_index'],fit[mode]['index'])
                self.assertEqual(actual['success'],fit[mode]['success'])

    def test_seed_contains_no_new_evaluation_examples(self):
        report = read(train.DEST/'seed/training.json')
        self.assertEqual(report['preferences']['pairs'],76)
        self.assertEqual((report['replay'],report['before']['rows']),(2192,431))
        self.assertEqual(len(report['inputs']),1012)
        current = {k for k in report['inputs'] if k.startswith('drive/')}
        self.assertEqual(current,{f'drive/branches/{s}/{mode}-{i:03d}' for s in branch.DESIGN
                                  for i,_ in branch.DESIGN[s] for mode in branch.MODES})
        self.assertFalse(any('/ablate/' in k or '/qualify/' in k for k in report['inputs']))
        for model in learn.load(train.DEST/'seed').values():
            self.assertFalse(model.flags.writeable)
        for name in ('branches','qualify','paired','ablate','seed'):
            with self.assertRaises(ValueError):
                train.exploration(name,{})

    def test_recent_pairs_and_online_lineage(self):
        recent = train.recent_scores()
        previous = read(train.DEST/'seed/training.json')
        keys = set(previous['inputs'])
        for stage in train.STAGES[1:]:
            current = read(train.DEST/stage/'training.json')
            keys.update(f'drive/{stage}/{s}/explore-{i:03d}' for s in ('low','high') for i in range(8))
            self.assertEqual(keys,set(current['inputs']))
            self.assertEqual(current['details']['warm_start'],previous['hashes']['weights'])
            self.assertEqual(current['before'],previous['deployed'])
            self.assertEqual(recent[stage]['pairs'],20)
            self.assertTrue(np.isfinite(recent[stage]['expected_return']))
            self.assertEqual(recent[stage]['discordant_passes'],0)
            previous = current

    def test_ranking_projection_preserves_new_costs(self):
        row = dict(stage_cost_m=.003,world_cost_m=-.0086,fork_cost_m=0.,
                   guard_cost_m=.00095,drive_cost_m=-.005,clearance_mm=9.,
                   raw_peaks_mm=[[3.],[4.],[5.]],sigma_mm=2.,path=[[[.010,0.]]],
                   unrotated=[[[.020,0.]]])
        plan = dict(horizon=dict(finalists=[row]))
        result = policy_audit.project(plan,np.zeros(2))['horizon']['finalists'][0]
        self.assertAlmostEqual(result['fork_cost_m'],.003-.0086+.00095-.005)
        self.assertEqual(row['fork_cost_m'],0.)
        for key,invalid in [('drive_cost_m',.031),('guard_cost_m',-.001),('guard_cost_m',np.nan)]:
            with self.assertRaises(ValueError):
                policy_audit.project(dict(horizon=dict(finalists=[dict(row,**{key:invalid})])),np.zeros(2))
        row['guard_cost_m'] = .003
        with self.assertRaises(AssertionError):
            policy_audit.project(plan,np.zeros(2))


if __name__=='__main__':
    main()
