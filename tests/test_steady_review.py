"""Offline recount and single-interpreter ZIP checks for V156."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from tools import steady_review as review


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
            np.savez(stem.with_suffix('.npz'), state=xy, ticks=np.arange(0, 2*n+1, 2), servo_ticks=[],
                     goal=np.array([.009, 0.]))
            log = dict(split=row['split'], case=row['case'], mode=arm, events=[[] for _ in range(n)],
                       plans=[dict(planning_ms=t) for t in a['profile']])
            stem.with_suffix('.json').write_text(json.dumps(log), encoding='utf8')
            a.update(ticks=2*n, final_mm=9., success=max(a['peak_mm']) <= 20., peak_mm=max(a['peak_mm']))
    tail = dict(split='high', case=0, errors_by_horizon=[1., 2., 3., 30.], error_deg=30.)
    (root/'scores/paired.json').write_text(json.dumps(dict(cases=cases)), encoding='utf8')
    (root/'scores/tails.json').write_text(json.dumps(dict(rows=[tail], windows=1, above_30=0)), encoding='utf8')


class Review(unittest.TestCase):
    def test_matched_scene_outcomes_and_pooled_latency(self):
        data = cases()
        rows = review.recount(data)
        high = review.summary(data, rows, 'high')
        self.assertEqual(high['lost'], 27)
        self.assertEqual(high['full']['breaches'], 27)
        self.assertEqual(high['full']['call3'], dict(n=1, p95=90.))
        self.assertAlmostEqual(high['full']['call2']['p95'], 74.7)
        self.assertEqual(high['windows'], 1)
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
            with self.assertRaises(FileExistsError):
                review.build(folder, archive)

    def test_invalid_measurements_are_rejected(self):
        data = cases()
        data[2]['v148']['profile'][1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'timing'):
            review.recount(data)
        with self.assertRaisesRegex(ValueError, '27 cases'):
            review.recount(cases()[1:])
