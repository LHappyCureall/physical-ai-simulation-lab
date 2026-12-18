"""Synthetic V16 queue, scan provenance and three-policy scoring tests."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from unified_lab import arm_score as score


CMD = np.array([.34, .01, .45, .03, .34])
CELLS = tuple(np.array([[0., 0.], [.026, 0.]]) for _ in range(3))
POSE = np.tile([.44, .012, .116, 0., 0., 0., 1.], (3, 1))


class UnifiedArmTests(unittest.TestCase):
    def test_open_freezes_queue_and_closed_drops_on_loss(self):
        images, goal = np.arange(3), np.array([.6, .01])
        for mode in score.MODES:
            seen = [POSE, POSE+.01, np.full_like(POSE, np.nan)]
            decisions = [dict(commands=[CMD, CMD+.01]), dict(commands=[CMD+.02])]
            with patch.object(score, 'estimate', side_effect=seen) as observer, patch.object(
                    score, 'plan', side_effect=decisions) as planner:
                _, _, actions, status = score._replay(images, images, None, None, goal, mode, None, CELLS)
            self.assertEqual(status, 'planner stop' if mode == 'open' else 'lost pose')
            self.assertEqual(planner.call_count, 1 if mode == 'open' else 2)
            np.testing.assert_array_equal(actions, [CMD, CMD+(.01 if mode == 'open' else .02)])
            for k, call in enumerate(planner.call_args_list):
                np.testing.assert_array_equal(call.args[0], seen[k])
                self.assertEqual(call.args[2], 3-k)
                self.assertIs(call.args[4], CELLS)
                if mode == 'guarded':
                    self.assertTrue(call.kwargs['guarded'])
                    np.testing.assert_array_equal(call.kwargs['incumbent'], [] if k == 0 else [CMD+.01])
                else:
                    self.assertNotIn('incumbent', call.kwargs)
            self.assertEqual([c.args[0] for c in observer.call_args_list], [0, 1, 2])
            for call in observer.call_args_list:
                self.assertIs(call.args[4], CELLS)
                self.assertTrue(call.kwargs['tabletop'])

    def test_retention_is_relative_to_previous_queue(self):
        proposals = [dict(commands=[CMD, CMD, CMD]), dict(commands=[CMD+.001, CMD+.002]),
                     dict(commands=[CMD+.002]), dict(commands=[])]
        self.assertEqual(score._retention(proposals), dict(incumbent_compared=2,
                                                           incumbent_retained=1, incumbent_changed=1))
        self.assertEqual(score._retention([])['incumbent_compared'], 0)

    def test_paired_regressions_have_strict_thresholds(self):
        actions = dict(open=CMD[None], closed=CMD[None], guarded=CMD[None]+.01)
        a = dict(open=dict(final_mm=5.), closed=dict(final_mm=10.), guarded=dict(final_mm=11.))
        b = dict(open=dict(final_mm=20.), closed=dict(final_mm=15.), guarded=dict(final_mm=9.))
        kwargs = [score._pair('open', 'guarded', x, actions) for x in (a, b)]
        summary = score._comparison(kwargs)
        self.assertEqual(summary['losses_over_5mm'], 1)
        self.assertEqual(summary['wins_over_5mm'], 1)
        self.assertEqual(summary['first_matching'], 0)
        self.assertEqual(summary['worst_regression_mm'], 6.)
        self.assertEqual(summary['improvement_mm'], 2.5)
        summary = score._comparison([score._pair('open', 'closed', x, actions) for x in (a, b)])
        self.assertEqual(summary['losses_over_5mm'], 0)
        self.assertEqual(summary['wins_over_5mm'], 0)
        self.assertEqual(summary['first_matching'], 2)
        self.assertEqual(summary['wins'], 1)
        self.assertEqual(summary['losses'], 1)

    def test_scan_uses_pixels_and_checks_independent_recording(self):
        with TemporaryDirectory() as folder:
            file = Path(folder)/'scan.npz'
            np.savez(file, rgb=np.array([1]), depth=np.array([2]), K=np.eye(3), T=np.eye(4),
                     **{f'cells_{i}': x for i, x in enumerate(CELLS)})
            sha = hashlib.sha256(file.read_bytes()).hexdigest()
            with patch.object(score, 'scan', return_value=CELLS) as scan:
                with self.assertRaises(ValueError):
                    score._scan(file, 'bad digest')
                _, _, inferred = score._scan(file, sha)
                scan.assert_called_once()
                self.assertEqual(len(scan.call_args.args), 4)
                self.assertIs(inferred, CELLS)
            with patch.object(score, 'scan', return_value=tuple(c+.001 for c in CELLS)):
                with self.assertRaises(AssertionError):
                    score._scan(file, sha)
            permuted = tuple(c[::-1] for c in CELLS)
            self.assertEqual(score._scan_errors(permuted, CELLS)['hausdorff_mm'], [0., 0., 0.])

    def test_replay_one_stroke_including_feedback_and_contact(self):
        phase = np.array([0, 1]+[2]*81+[3, 4, 5])
        n = len(phase)
        frames = np.arange(2)
        goal = np.array([.450, .012])
        z = dict(hz=240, initial=POSE, goal=goal, ticks=np.array([0, n]), actions=CMD[None],
                 phase=phase, q=np.zeros((n+1, 9)), tcp=np.zeros((n+1, 3)), state=np.zeros((n+1, 3, 13)),
                 command_id=np.zeros(n, int), contact=np.zeros((n, 3, 3)), paddle=np.zeros((n, 3)),
                 rgb=frames, depth=frames, observed=np.stack((POSE, POSE)), K=np.eye(3), T=np.eye(4))
        z['state'][..., :7] = POSE
        z['state'][-1, 0, 0] += .004
        z['q'][4, 0] = .2
        z['paddle'][8, 0] = .07
        z['contact'][9, 2, 0] = z['contact'][9, 0, 2] = .05
        plans = [dict(commands=[CMD.tolist()], predicted=[POSE.tolist()], evaluated=1, cost_m=.012),
                 dict(commands=[], reason='stop')]
        log = dict(split='dev', case=0, mode='guarded', plans=plans, status='planner stop',
                   planner_ticks=[0, n], ticks=[0, n], actions=[CMD.tolist()],
                   paddle_Ns=z['paddle'].sum(0).tolist(), contact_Ns=z['contact'].sum(0).tolist())
        with TemporaryDirectory() as folder:
            src = Path(folder)
            np.savez(src/'guarded-000.npz', **z)
            (src/'guarded-000.json').write_text(json.dumps(log), encoding='utf8')
            with patch.object(score, 'estimate', return_value=POSE), patch.object(score, 'plan', side_effect=plans):
                result, _, _ = score._trial(src, 'dev', 0, 'guarded', POSE, goal, None, z['K'], z['T'], CELLS)
        self.assertAlmostEqual(result['final_mm'], 6.)
        summary = score._mode_summary([result])
        self.assertEqual(summary['strokes_with_target'], 1)
        self.assertEqual(summary['strokes_with_pair'], 1)
        self.assertAlmostEqual(summary['contact_Ns'], .05)
        self.assertAlmostEqual(summary['predicted_target_xyz_mm'], 4.)
        self.assertEqual(summary['stopped'], 1)


if __name__ == '__main__':
    unittest.main()
