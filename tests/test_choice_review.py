"""Offline recount and single-interpreter ZIP checks for V160."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from tools import choice_review as review


def cases():
    rows = []
    for i, (split, case) in enumerate(sorted(review.base.LAYOUTS)):
        row = dict(split=split, case=case, first=review.base.MODES[i%2])
        n = 5 if split == 'high' and case == 0 else 2
        for arm in review.base.MODES:
            row[arm] = dict(probe=str(i), side_mm=0., residual_mm=[9., 0.],
                            peak_mm=[0., 21. if arm == 'full' and split == 'high' else 20.],
                            profile=[5., 50.+case]+[90.]*(n-2),
                            effects=[dict.fromkeys(review.base.EFFECTS) for _ in range(n)],
                            searches=[dict(rl_changed=False, risk_changed=None)])
        row['decision3'] = None
        row['experts'] = [[] for _ in range(n)]
        if n == 5:
            a, b = [0., 0., .05, 0., .5], [0., 0., .07, 0., .5]
            row['decision3'] = dict(issued=b, proposed=1, selected=1, options=[
                dict(index=0, action=a, prior=0., updated=0.),
                dict(index=1, action=b, prior=.001, updated=-.002)])
            row['full']['searches'].append(dict(rl_changed=True, risk_changed=False))
        row['four_step_deg'] = 30. if n == 5 else None
        rows.append(row)
    return rows


def measurements(root, cases):
    (root/'scores').mkdir()
    for row in cases:
        dest = root/'paired'/row['split']
        dest.mkdir(parents=True, exist_ok=True)
        for arm in review.base.MODES:
            a = row[arm]
            n = len(a['effects'])
            stem = dest/f"{arm}-{row['case']:03d}"
            xy = np.zeros((2*n+1, 3, 13))
            xy[1, 2, 0] = a['peak_mm'][1]/1000.
            actions = [[0., 0., .05, 0., .5]]*n
            if n == 5:
                actions[2] = row['decision3']['issued']
            np.savez(stem.with_suffix('.npz'), actions=actions, state=xy, ticks=np.arange(0, 2*n+1, 2), servo_ticks=[],
                     goal=np.array([.009, 0.]))
            log = dict(split=row['split'], case=row['case'], mode=arm, actions=actions, events=[[] for _ in range(n)],
                       plans=[dict(planning_ms=t) for t in a['profile']])
            if n == 5:
                prior = dict(gain=0., dual=0., prob=0.)
                options = row['decision3']['options']
                checks = dict(proposed=1, selected=1, rows=[
                    dict(total_m=v['updated'], rl_m=v['updated']-v['prior'],
                         blocked=False, rl=dict(prior=prior)) for v in options])
                log['plans'][2].update(descent128=checks, commands=[actions[2]], horizon=dict(
                    finalists=[dict(commands=[v['action']]) for v in options]))
            stem.with_suffix('.json').write_text(json.dumps(log), encoding='utf8')
            a.update(ticks=2*n, final_mm=9., success=max(a['peak_mm']) <= 20., peak_mm=max(a['peak_mm']))
    tail = dict(split='high', case=0, errors_by_horizon=[1., 2., 3., 30.], error_deg=30.)
    (root/'scores/paired.json').write_text(json.dumps(dict(cases=cases)), encoding='utf8')
    (root/'scores/tails.json').write_text(json.dumps(dict(rows=[tail], windows=1, above_30=0)), encoding='utf8')


class Review(unittest.TestCase):
    def test_policy_switches_exclude_stroke_boundaries(self):
        r = review.switches([[], ['joint', 'joint', 'guard'], ['damped', 'joint', 'guard']])
        self.assertEqual(r, dict(joint_updates=3, damped_updates=1, guard_updates=2, within_push_switches=3))
        with self.assertRaises(ValueError):
            review.switches([['unknown']])

    def test_selection_can_be_lost_after_a_safety_check(self):
        data = next(c['decision3'] for c in cases() if c['decision3'])
        result = review.rank(data)
        self.assertTrue(result['replaced'])
        self.assertAlmostEqual(result['separation_mm'], 20.)
        data.update(selected=None, issued=None)
        result = review.rank(data)
        self.assertTrue(result['reranked'])
        self.assertFalse(result['replaced'])
        data.update(selected=0, issued=data['options'][0]['action'])
        self.assertFalse(review.rank(data)['replaced'])

    def test_reordered_candidates_can_share_the_first_command(self):
        data = next(c['decision3'] for c in cases() if c['decision3'])
        data['options'][0]['action'] = list(data['issued'])
        self.assertFalse(review.rank(data)['replaced'])
        data['options'][0]['action'][4] += .05
        self.assertTrue(review.rank(data)['replaced'])
        data['issued'] = data['options'][0]['action']
        with self.assertRaisesRegex(ValueError, 'Inconsistent selected'):
            review.rank(data)

    def test_matched_scene_outcomes_and_pooled_latency(self):
        data = cases()
        rows = review.recount(data)
        high = review.summary(data, rows, 'high')
        self.assertEqual(high['lost'], 27)
        self.assertEqual(high['full']['breaches'], 27)
        self.assertEqual(high['full']['call3'], dict(n=1, p95=90.))
        self.assertAlmostEqual(high['full']['call2']['p95'], 74.7)
        self.assertEqual(high['windows'], 1)
        self.assertEqual(high['replacements'], 1)
        self.assertEqual(high['losses_on_changes'], 1)
        self.assertEqual(high['mean_deg'], 30.)
        self.assertEqual(high['severe'], 0)
        low = review.summary(data, rows, 'low')
        self.assertEqual(low['lost'], 0)
        self.assertIsNone(low['full']['call3']['p95'])
        self.assertIsNone(low['mean_deg'])
        self.assertEqual(review.summary(data, review.recount(data, limit=21.))['lost'], 0)
        with self.assertRaises(ValueError):
            review.summary(data, rows, 'other')

    def test_zip_runs_without_site_packages(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            measurements(folder, cases())
            archive = folder/'review.zip'
            review.build(folder, archive)
            with ZipFile(archive) as f:
                self.assertEqual(len(json.loads(f.read('results.json'))), 108)
            out = folder/'report.csv'
            p = subprocess.run([sys.executable, '-I', '-S', str(archive), '--csv', str(out)],
                               cwd=folder, capture_output=True, text=True, check=True)
            self.assertIn('High layouts 27 gained 0 lost 27', p.stdout)
            self.assertIn('Overall layouts 108 gained 0 lost 27', p.stdout)
            self.assertIn('1 windows, mean 30.000 deg', p.stdout)
            with out.open(encoding='utf8', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 108)
            self.assertEqual(sum(r['full_call3_ms'] != '' for r in rows), 1)
            self.assertEqual(sum(r['push3_replaced'] == 'True' for r in rows), 1)
            self.assertIn('distinct commands issued after reranking 1', p.stdout)
            with self.assertRaises(FileExistsError):
                review.build(folder, archive)

    def test_invalid_measurements_are_rejected(self):
        data = cases()
        data[2]['v148']['profile'][1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'timing'):
            review.recount(data)
        changed = cases()
        next(c['decision3'] for c in changed if c['decision3'])['options'][0]['updated'] = -.01
        with self.assertRaisesRegex(ValueError, 'Inconsistent selected'):
            review.recount(changed)
        with self.assertRaisesRegex(ValueError, '27 cases'):
            review.recount(cases()[1:])
