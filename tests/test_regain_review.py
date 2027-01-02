"""Test the portable V176 reader with synthetic records only."""
import csv
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools import regain_review as review


def panel():
    rows = []
    for scene in review.SCENES:
        for i in range(review.N):
            row = dict(split=scene, case=i, first=review.MODES[i%3], probe=f'{scene}-{i}',
                       rotation_deg=8. if i == 0 else None, braked=i == 0, retimed=0, extra=1,
                       side=0, topup=0, reranked=0, survived=0)
            for mode in review.MODES:
                row[mode] = dict(final_mm=10. if mode == 'full' or i else 11.,
                                 peak_mm=20., ms=[20., 35., 40., 58., 61.])
            rows.append(row)
    return rows


class Review(TestCase):
    def test_thresholds_and_paired_counts(self):
        rows = panel()
        self.assertAlmostEqual(review.percentile([30., 20., 40.]), 39.)
        self.assertTrue(review.verdict(rows[0]['full'], 10., 20.))
        self.assertFalse(review.verdict(rows[0]['full'], 10., 19.9))
        self.assertEqual(review.contrasts(review.evaluate(rows), 'v172'), (4, 0, .125))
        self.assertEqual(review.contrasts(review.evaluate(rows, 11.), 'v148'), (0, 0, 1.))
        self.assertEqual(sum(r['full_breach'] for r in review.evaluate(rows, drift=19.)), 108)

    def test_incomplete_or_inconsistent_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            review.evaluate(panel()[:-1])
        for changes in [dict(probe='low-1'), dict(first='full'), dict(rotation_deg=float('nan')),
                        dict(survived=1), dict(retimed=2), dict(topup=5)]:
            rows = panel()
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                review.evaluate(rows)
        for changes in [dict(ms=[]), dict(ms=[0.]), dict(final_mm=float('inf')), dict(peak_mm=-1.)]:
            rows = panel()
            rows[0]['v172'].update(changes)
            with self.assertRaises(ValueError):
                review.evaluate(rows)

    def test_standalone_zip_with_python_standard_library(self):
        blob = review.package(panel())
        self.assertEqual(blob, review.package(panel()))
        with TemporaryDirectory() as tmp:
            archive = Path(tmp)/'review.zip'
            path = Path(tmp)/'cases.csv'
            archive.write_bytes(blob)
            command = [sys.executable, '-I', '-S', '-B', str(archive), '--csv', str(path)]
            result = run(command, check=True, capture_output=True, text=True)
            self.assertIn('vs v172 4 0 0.125', result.stdout)
            self.assertIn('4 windows, mean 8.000 deg', result.stdout)
            with path.open(encoding='utf8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 108)
            self.assertEqual(rows[0]['v172_pass'], '0')
            self.assertEqual(rows[0]['full_pass'], '1')
            self.assertEqual(rows[0]['v148_plan5_ms'], '61.0')
            before = path.read_bytes()
            self.assertNotEqual(run(command, capture_output=True).returncode, 0)
            self.assertEqual(path.read_bytes(), before)
