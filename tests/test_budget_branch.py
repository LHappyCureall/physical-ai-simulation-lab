"""V57 uses measured prefixes and alternatives from the original feasible set."""
from copy import deepcopy
import unittest

import numpy as np

from budget_lab import branch, branch_score as score
from pose_lab.audit import read


class BranchDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = {s:branch.schedule(s) for s in branch.DESIGN}
        cls.report = read(score.ROOT/'scores.json')

    def test_complete_schedule_matches_captures(self):
        for s,spec in self.specs.items():
            self.assertEqual(spec,read(score.ROOT/s/'schedule.json'))
            self.assertEqual(len({r['case'] for r in spec['cases']}),6)
            for j,row in enumerate(spec['cases']):
                self.assertEqual(row['order'][0],branch.MODES[j%2])
        mechanisms = {(r['split'],r['case'],r['push']) for r in self.report['cases']
                      if r['no_onset_matches_alternative']}
        self.assertEqual(mechanisms,{('low',35,4),('low',49,4),('high',12,4),('high',32,3)})
        self.assertEqual(self.report['summary'],score.summary(self.report['cases']))

    def test_commands_drawn_from_reviewed_pool(self):
        for s,spec in self.specs.items():
            for item in spec['cases']:
                stem = branch.source(s,item['case'])
                k = item['fork_index']
                p = read(stem.with_suffix('.json'))['plans'][k]
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                    start,goal = z['observed'][k],z['goal']
                original = deepcopy(p)
                a,b = [branch.intervene(p,m,item,start,goal) for m in branch.MODES]
                self.assertEqual(a,original)
                self.assertEqual(p,original)
                self.assertNotEqual(a['commands'][0],b['commands'][0])
                h = b['horizon']
                pool = h['finalists']
                expected = min((r for r in pool if r['body']==0 and r['feasible'] and r['peak_mm']<=20.
                                and r['commands'][0]!=a['commands'][0]),key=lambda r:r['base_cost_m'])
                self.assertEqual(pool[h['selected']],expected)
                self.assertEqual(b['commands'],expected['commands'])
                self.assertEqual(b['predicted'],expected['path'])

    def test_reject_unsafe_or_duplicate_alternatives(self):
        item = self.specs['low']['cases'][0]
        orig = read(branch.source('low',35).with_suffix('.json'))['plans'][3]
        for change in (dict(peak_mm=20.01),dict(feasible=False),dict(body=2),
                       dict(commands=orig['commands'])):
            p = deepcopy(orig)
            p['horizon']['finalists'][item['alternative']].update(change)
            with self.assertRaises(ValueError):
                branch.intervene(p,'alternative',item,None,None)

    def test_physical_restart_and_cache(self):
        p = branch.source('low',35)
        log = read(p.with_suffix('.json'))
        plans = log['plans']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as archive:
            src = dict(archive)
        cache = dict(moves=99,target_steps=[5],follow=np.zeros(5))
        k = 3
        history = branch.history(cache,src,plans,k)
        expected = [0]+[i for i in range(1,k) if not plans[i]['horizon']['body']]
        self.assertEqual(cache['target_steps'],expected)
        self.assertEqual(cache['moves'],k-len(expected))
        np.testing.assert_allclose([item[-1] for item in history],log['hand_impulse_Ns'][:k])
        data = []
        for mode in branch.MODES:
            stem = score.ROOT/'low'/f'{mode}-035'
            info = read(stem.with_suffix('.json'))
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as archive:
                z = dict(archive)
            score.verify_prefix(src,z,k,info)
            data.append(z)
        t = src['ticks'][k]
        for key in ('q','state'):
            np.testing.assert_array_equal(data[0][key][t],data[1][key][t])
        z['state'][t,2,0] += .001
        with self.assertRaises(ValueError):
            score.verify_prefix(src,z,k,info)
        z['state'][t] = data[0]['state'][t]
        z['paddle'][t-1] += .001
        with self.assertRaises(AssertionError):
            score.verify_prefix(src,z,k,info)
