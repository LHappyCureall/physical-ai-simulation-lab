"""Check the V152 zipapp on generated recordings. No Isaac runtime is needed."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from tools import belief_review as app


def fixture(root):
    (root/'scores').mkdir()
    rows = []
    angles = []
    for index, (split, case) in enumerate(sorted(app.LAYOUTS)):
        folder = root/'paired'/split
        folder.mkdir(parents=True, exist_ok=True)
        n = 5 if index < 2 else 2
        row = dict(split=split, case=case, first=app.MODES[index%2])
        for mode in app.MODES:
            stem = folder/f'{mode}-{case:03d}'
            target = .010 if mode == 'full' else .012
            drift = .021 if index == 0 else .020
            state = np.zeros((2*n+1, 3, 13))
            state[1, 2, 1] = drift  # The neighbor returns before the endpoint.
            ticks = np.arange(0, 2*n+1, 2)
            np.savez(stem.with_suffix('.npz'), state=state, goal=[target, 0.], ticks=ticks, servo_ticks=[3])
            events = [[] for _ in range(n)]
            events[1].append(dict(lateral_mm=-1., early_trim_mm=0., trim_mm=0., early_alarm=False,
                                  joint_gain_mm=.15, vision_shift_mm=.2))
            times = [10., 30.]+[20.]*(n-2)
            log = dict(split=split, case=case, mode=mode, plans=[dict(planning_ms=t) for t in times], events=events)
            stem.with_suffix('.json').write_text(json.dumps(log), encoding='utf8')
            effects = [dict.fromkeys(app.EFFECTS) for _ in range(n)]
            effects[1].update(side=3, joint=3, vision=3)
            row[mode] = dict(final_mm=1000*target, peak_mm=1000*drift, side_mm=0., ticks=2*n,
                             success=mode == 'full' and index != 0, profile=times, effects=effects,
                             searches=[dict(rl_changed=index == 0, risk_changed=None)],
                             probe=f'{index:064x}')
        if n == 5:
            angle = 30.+index
            angles.append(dict(split=split, case=case, error_deg=angle, errors_by_horizon=[1., 2., 3., angle]))
        rows.append(row)
    (root/'scores/paired.json').write_text(json.dumps(dict(cases=rows)), encoding='utf8')
    (root/'scores/tails.json').write_text(json.dumps(dict(windows=2, above_30=1, rows=angles[::-1])), encoding='utf8')


class PortableReview(unittest.TestCase):
    def test_isolated_zipapp_recounts_four_step_and_reapplies_tolerances(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder)
            archive = folder/'review.zip'
            app.build(folder, archive)
            with ZipFile(archive) as content:
                self.assertEqual(set(content.namelist()), {'__main__.py', 'results.json'})
                data = json.loads(content.read('results.json'))
            rows = app.review(data)
            self.assertEqual(sum(r['full_pass'] for r in rows), 107)
            self.assertEqual(sum(r['v148_pass'] for r in rows), 0)
            self.assertEqual([r['above_30'] for r in rows[:3]], [False, True, None])
            output = folder/'rows.csv'
            # Isolated Python without site packages must suffice for the portable artifact.
            proc = subprocess.run([sys.executable, '-I', '-S', str(archive), '--csv', str(output),
                                   '--goal-mm', '12', '--drift-mm', '21'], cwd=folder, check=True,
                                  stdout=subprocess.PIPE, text=True)
            self.assertIn('v148 passes 108 of 108', proc.stdout)
            self.assertIn('full passes 108 of 108', proc.stdout)
            self.assertIn('joint_pushes=108', proc.stdout)
            self.assertIn('vision_pushes=108', proc.stdout)
            self.assertIn('rl_changed=1', proc.stdout)
            self.assertIn('2 windows, mean 30.5 deg, above 30 deg 1', proc.stdout)
            with output.open(encoding='utf8', newline='') as file:
                lines = list(csv.DictReader(file))
            self.assertEqual(len(lines), 108)
            self.assertEqual(lines[2]['four_step_deg'], '')
            self.assertEqual(lines[0]['full_peak_mm'], '21.0')
            self.assertEqual(lines[0]['lateral_pushes'], '1')
            with self.assertRaises(FileExistsError):
                app.build(folder, archive)
            data[0]['four_step_deg'] = None
            with self.assertRaisesRegex(ValueError, 'Four post-probe'):
                app.review(data)
            data[0]['v148']['probe'] = 'other'
            with self.assertRaisesRegex(ValueError, 'Mismatched'):
                app.review(data)
            with self.assertRaisesRegex(ValueError, '27 cases'):
                app.review(data[:-1])

    def test_tail_windows_must_be_unique_and_match_issued_horizon(self):
        row = dict(split='low', case=1, error_deg=45., errors_by_horizon=[1., 2., 3., 45.])
        for data in (dict(windows=2, above_30=2, rows=[row, row]),
                     dict(windows=1, above_30=0, rows=[row]),
                     dict(windows=1, above_30=1, rows=[dict(row, error_deg=42.)])):
            with self.assertRaises(ValueError):
                app.tails(data)

    def test_changed_servo_onset_is_detected(self):
        event = dict.fromkeys(app.EFFECTS.values(), 0.)
        event['joint_gain_mm'] = .4
        effect = dict.fromkeys(app.EFFECTS)
        effect['joint'] = 34
        app.check_events([[event]], [34], [effect])
        with self.assertRaises(ValueError):
            app.check_events([[event]], [35], [effect])

    def test_interpolated_latency_and_tolerance_bounds(self):
        self.assertAlmostEqual(app.p95([102., 2., 3.]), 92.1)
        for v in (float('nan'), float('inf'), -1.):
            with self.assertRaisesRegex(ValueError, 'tolerances'):
                app.review([], limit=v)
            with self.assertRaisesRegex(ValueError, 'tolerances'):
                app.review([], radius=v)
