"""Offline recount and single-interpreter ZIP checks for V164."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from tools import evidence_review as review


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
        row['frames'] = [[] for _ in range(n)]
        if n == 5:
            row['experts'][1] = ['joint', 'damped', 'guard']
            row['frames'][1] = [dict(tick=j, refresh_requested=True, extra_frame=j == 56,
                                     vision_shift_mm=.2 if j == 56 else 0.) for j in (48, 56, 64)]
            row['full']['effects'][1]['vision'] = 256
            a, b = [0., 0., .05, 0., .5], [0., 0., .07, 0., .5]
            row['decision3'] = dict(issued=b, proposed=1, selected=1, options=[
                dict(index=0, action=a, prior=0., updated=0., contact_risk=.64),
                dict(index=1, action=b, prior=.001, updated=-.002, contact_risk=.07)])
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
            xy = np.zeros((200*n+1, 3, 13))
            xy[1, 2, 0] = a['peak_mm'][1]/1000.
            actions = [[0., 0., .05, 0., .5]]*n
            if n == 5:
                actions[1] = [0., 0., .05, 0., .15]
                actions[2] = row['decision3']['issued']
            ticks = [248, 256, 264] if n == 5 and arm == 'full' else []
            np.savez(stem.with_suffix('.npz'), actions=actions, state=xy, ticks=np.arange(0, 200*n+1, 200), servo_ticks=ticks,
                     goal=np.array([.009, 0.]))
            log = dict(split=row['split'], case=row['case'], mode=arm, actions=actions, events=[[] for _ in range(n)],
                       plans=[dict(planning_ms=t) for t in a['profile']])
            if n == 5:
                prior = dict(gain=0., dual=0., prob=0.)
                if arm == 'full':
                    log['plans'][1].update(descent128=dict(selected=0, rows=[dict(refresh_requested=True,
                                                                                 refresh_score=.82)]))
                    zero = dict.fromkeys(review.base.EFFECTS.values(), 0.)
                    log['events'][1] = [dict(zero, **e, expert=m)
                                        for e, m in zip(row['frames'][1], row['experts'][1])]
                options = row['decision3']['options']
                checks = dict(proposed=1, selected=1, rows=[
                    dict(total_m=v['updated'], rl_m=v['updated']-v['prior'],
                         blocked=False, rl=dict(prior=prior, target=True,
                                               branch={'contact_risk':v['contact_risk']})) for v in options])
                log['plans'][2].update(descent128=checks, commands=[actions[2]], horizon=dict(
                    finalists=[dict(commands=[v['action']]) for v in options]))
            stem.with_suffix('.json').write_text(json.dumps(log), encoding='utf8')
            a.update(ticks=200*n, final_mm=9., success=max(a['peak_mm']) <= 20., peak_mm=max(a['peak_mm']))
    tail = dict(split='high', case=0, errors_by_horizon=[1., 2., 3., 30.], error_deg=30.)
    (root/'scores/paired.json').write_text(json.dumps(dict(cases=cases)), encoding='utf8')
    (root/'scores/tails.json').write_text(json.dumps(dict(rows=[tail], windows=1, above_30=0)), encoding='utf8')


class Review(unittest.TestCase):
    def test_exact_paired_probability(self):
        self.assertEqual(review.exact_p(0, 0), 1.)
        self.assertEqual(review.exact_p(4, 4), 1.)
        self.assertEqual(review.exact_p(0, 6), .03125)
        self.assertEqual(review.exact_p(5, 1), review.exact_p(1, 5))

    def test_trigger_is_not_a_delivered_frame(self):
        a = dict(tick=3, refresh_requested=True, extra_frame=False, vision_shift_mm=.2)
        b = dict(a, tick=5, extra_frame=True, vision_shift_mm=.1)
        stats = review.refresh_counts([[], [a], [a, b], [dict(a, refresh_requested=False)]])
        self.assertEqual(stats, dict(refresh_requests=2, refreshed_pushes=1, extra_frames=1,
                                     servo_frames=4, extra_max_shift_mm=.1))
        for item in (dict(b, tick=2), dict(b, refresh_requested=False), dict(b, extra_frame=1),
                     dict(b, vision_shift_mm=float('inf'))):
            with self.assertRaisesRegex(ValueError, 'visual refresh'):
                review.refresh_counts([[a, item]])

    def test_inactive_risk_is_not_zero_probability(self):
        d = next(c['decision3'] for c in cases() if c['decision3'])
        rows = [dict(rl=dict(target=False)), dict(rl=dict(target=True))]
        review.risk_fields(d, dict(plans=[{}, {}, dict(descent128=dict(rows=rows))]))
        self.assertIsNone(review.rank(d)['after']['contact_risk'])
        d['options'][0]['contact_risk'] = 1.2
        with self.assertRaisesRegex(ValueError, 'contact risk'):
            review.rank(d)

    def test_extra_exposures_are_clocked_against_the_chosen_candidate(self):
        trial = next(c for c in cases() if c['decision3'])
        d = dict(selected=0, rows=[dict(refresh_requested=True, refresh_score=.52)])
        log = dict(events=trial['frames'], actions=[[0., 0., .1, 0., .15]]*5, plans=[{}, dict(descent128=d)])
        self.assertEqual(review.checked_frames(log), trial['frames'])
        log['events'][1][0]['tick'] += 1
        with self.assertRaisesRegex(ValueError, 'nominal camera'):
            review.checked_frames(log)
        log['events'][1][0]['tick'] -= 1
        log['events'][1][1]['tick'] += 1
        with self.assertRaisesRegex(ValueError, 'scheduled midpoints'):
            review.checked_frames(log)
        d['rows'][0]['refresh_requested'] = False
        with self.assertRaisesRegex(ValueError, 'issued plan'):
            review.checked_frames(log)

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
        self.assertEqual(high['extra_frames'], 1)
        self.assertAlmostEqual(high['mcnemar_p'], 2./2**27)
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
            self.assertEqual(sum(int(r['extra_frames']) for r in rows), 1)
            self.assertEqual(next(r['push3_after_risk'] for r in rows if r['push3_replaced'] == 'True'), '0.07')
            self.assertIn('distinct commands issued after reranking 1', p.stdout)
            self.assertIn('extra frames 1 of 3', p.stdout)
            self.assertIn('V148 versus experimental V164', p.stdout)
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
        bad = cases()
        next(c for c in bad if c['decision3'])['frames'][1].pop()
        with self.assertRaisesRegex(ValueError, 'Incomplete visual refresh'):
            review.recount(bad)
