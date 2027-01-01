"""Offline recount and single-interpreter ZIP checks for V168."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from tools import carry_review as review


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
        row['replays'] = []
        row['experts'] = [[] for _ in range(n)]
        row['frames'] = [[] for _ in range(n)]
        if n == 5:
            row['experts'][1] = ['joint', 'damped', 'guard']
            row['frames'][1] = [dict(tick=j, refresh_requested=True, extra_frame=j == 56,
                                     vision_shift_mm=.2 if j == 56 else 0.,
                                     rebuilt=2 if j == 48 else 0, rebuild_mm=3.5 if j == 48 else 0.,
                                     shadow_brake=False, shadow_stop=False, shadow_drift_mm=0.,
                                     axes_forward_mm=.4, axes_left_mm=-.3 if j == 56 else 0.) for j in (48, 56, 64)]
            row['full']['effects'][1]['vision'] = 256
            a, b = [0., 0., .05, 0., .5], [0., 0., .07, 0., .5]
            row['decision3'] = dict(issued=b, proposed=1, selected=1, options=[
                dict(index=0, action=a, prior=0., updated=0., contact_risk=.64),
                dict(index=1, action=b, prior=.001, updated=-.002, contact_risk=.07)])
            row['replays'] = [
                dict(split=split, case=case, repeat=r, prefix='shared', changed=True,
                     full=dict(final_mm=9., peak_mm=20., kept=True, success=True, action=b.copy()),
                     norl=dict(final_mm=12., peak_mm=0., kept=True, success=False, action=a.copy()))
                for r in (0, 1)]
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


    impact = dict(rows=[r for c in cases for r in c['replays']][::-1],
                  counts=dict(distinct_starts=1, stable_wins=1))
    (root/'scores/impact.json').write_text(json.dumps(impact), encoding='utf8')


def record():
    return next(c for c in cases() if c['decision3'])


class Review(unittest.TestCase):
    def test_repeated_advantage_vs_paired_loss(self):
        data = cases()
        rows = review.recount(data)
        high = review.summary(data, rows, 'high')
        self.assertEqual(high['lost'], 27)
        self.assertEqual(high['repeated_start'], 1)
        self.assertEqual(high['confirmed_twice'], 1)
        self.assertEqual(high['stable_win'], 1)
        self.assertEqual(high['stable_loss'], 0)
        self.assertEqual(high['joint_axis_frames'], 1)
        self.assertEqual(high['compensated_pushes'], 1)
        self.assertEqual(high['reconstructed_frames'], 1)
        self.assertEqual(high['reconstructed_poses'], 2)
        self.assertEqual(review.summary(data, rows, 'west')['stable_win'], 0)
        self.assertEqual(review.summary(data, review.recount(data, radius=12.))['stable_win'], 0)
        self.assertEqual(review.summary(data, review.recount(data, limit=21.))['lost'], 0)

    def test_either_veto_excludes_the_pair(self):
        trial = record()
        for m in ('full','norl'):
            r = trial['replays'][0]
            r[m]['kept'] = r['changed'] = False
            result = review.repeats(trial, 10., 20.)
            self.assertTrue(result['repeated_start'])
            self.assertFalse(result['confirmed_twice'])
            self.assertFalse(result['stable_win'])
            self.assertIsNone(result['replay_1_delta'])
            self.assertEqual(result['replay_2_delta'], 1)
            r[m]['kept'] = r['changed'] = True

    def test_no_replay_after_primary_veto(self):
        trial = record()
        trial['decision3'].update(issued=None, selected=None)
        with self.assertRaisesRegex(ValueError, 'repeat'):
            review.repeats(trial, 10., 20.)
        trial['replays'].clear()
        self.assertFalse(review.repeats(trial, 10., 20.)['repeated_start'])

    def test_inconsistent_interventions_fail(self):
        for key, value in (('prefix','other'),('repeat',0),('case',4),('split','west'),('changed',False)):
            trial = record()
            trial['replays'][1][key] = value
            with self.assertRaises(ValueError):
                review.repeats(trial, 10., 20.)
        for key, value in (('action',None),('action',[1.]*5),('final_mm',float('nan')),
                           ('peak_mm',21.),('success',False),('kept',1)):
            trial = record()
            trial['replays'][1]['full'][key] = value
            with self.assertRaises(ValueError):
                review.repeats(trial, 10., 20.)

    def test_reconstruction_validation(self):
        observed = record()['frames'][1]
        for key, value in (('rebuilt',4),('rebuilt',False),('rebuilt',0),('rebuild_mm',-1.),
                           ('axes_left_mm',float('inf')),('axes_forward_mm',None)):
            invalid = dict(observed[0], **{key:value})
            with self.assertRaises(ValueError):
                review.corrections([[invalid]])
        self.assertIsNone(review.corrections([[]])['max_rebuild_mm'])

    def test_reconstruction_latch_resets_only_on_a_new_stroke(self):
        a,b = record()['frames'][1][:2]
        a.update(shadow_brake=True, shadow_stop=True, shadow_drift_mm=18.)
        with self.assertRaisesRegex(ValueError, 'reconstruction guard'):
            review.corrections([[a,b]])
        self.assertEqual(review.corrections([[a],[b]])['guarded_pushes'], 1)
        self.assertEqual(review.corrections([[a,dict(b,shadow_stop=True)]])['guarded_pushes'], 1)

    def test_irreproducible_loss(self):
        trial = record()
        for r in trial['replays']:
            r['full'].update(final_mm=11., success=False)
            r['norl'].update(final_mm=3., success=True)
        self.assertTrue(review.repeats(trial, 10., 20.)['stable_loss'])
        trial['replays'][0]['full'].update(final_mm=4., success=True)
        result = review.repeats(trial, 10., 20.)
        self.assertFalse(result['stable_loss'])
        self.assertEqual(result['replay_1_delta'], 0)
        self.assertEqual(result['replay_2_delta'], -1)

    def test_no_changed_choices(self):
        data = cases()
        case = next(c for c in data if c['decision3'])
        case['decision3']['options'][1]['prior'] = -.002
        case['full']['searches'][1]['rl_changed'] = False
        case['replays'] = []
        stats = review.summary(data, review.recount(data))
        self.assertEqual(stats['repeated_start'], 0)
        self.assertEqual(stats['stable_loss'], 0)
        self.assertEqual(stats['stable_win'], 0)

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
            self.assertIn('V148 versus experimental V168', p.stdout)
            self.assertIn('distinct commands twice 1 wins twice 1 losses twice 0', p.stdout)
            self.assertIn('frames with two correction axes 1', p.stdout)
            self.assertNotIn('V164', p.stdout)
            self.assertEqual(sum(r['stable_win'] == 'True' for r in rows),1)
            with self.assertRaises(FileExistsError):
                review.build(folder, archive)
