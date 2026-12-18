"""V22 hidden-property checks using synthetic observations and planner outputs."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, FLOOR, HEIGHT
from unified_lab.vision import scan
from spatial_lab import arm_score as score
from spatial_lab.robot import MODES, arm_layout, robot
from object_lab.protocol import POOL
from unified_lab.shapes import catalog, offsets


CMD = np.array([.34, .01, .45, .03, .34])
PROPS = np.array([[.2, .31], [.22, .24], [.25, .37]])


class SpatialArmTests(unittest.TestCase):
    def test_disjoint_layouts_permutation_and_masses(self):
        unique = set()
        panels = {}
        for split, count, mu in [('dev', 3, .313), ('low', 6, .187), ('high', 6, .477)]:
            rows = robot(split)
            self.assertEqual(len(rows), count)
            for row, other in zip(rows, robot(split)):
                for actual, repeat in zip(row, other):
                    np.testing.assert_array_equal(actual, repeat)
                s, goal, props = row
                self.assertEqual(s.shape, (3, 7))
                self.assertGreater(goal[0], s[0, 0]+.1)
                self.assertEqual(props[0, 1], mu)
                unique.add(s.tobytes())
                radius = np.array([np.linalg.norm(c, axis=1).max()+CELL/np.sqrt(2.)
                                   for c in arm_layout(split)])
                gap = np.linalg.norm(s[:, None, :2]-s[None, :, :2], axis=-1)-radius[:, None]-radius
                self.assertGreater((gap+np.eye(3)).min(), .015)
            panels[split] = np.array([p[0, 0] for _, _, p in rows])
            self.assertEqual(len(set(panels[split])), count)
            for g in arm_layout(split):
                self.assertFalse(any(np.array_equal(offsets(catalog()[i]), g) for i in POOL))
        self.assertEqual(len(unique), 15)
        np.testing.assert_array_equal(sorted(panels['low']), sorted(panels['high']))
        self.assertFalse(np.array_equal(panels['low'], panels['high']))
        for a, b in zip(arm_layout('low'), arm_layout('high')):
            np.testing.assert_array_equal(a, b)

    def test_single_probe_and_two_followups_use_only_past_strokes(self):
        rgb = np.arange(4)
        poses = [np.full((3, 7), float(t)) for t in rgb]
        goal = np.array([.578, .008])
        proposals = [dict(commands=[CMD]), dict(commands=[CMD+.01, CMD+.02]), dict(commands=[CMD+.02])]
        impulses = [.12, .31, .07]
        for mode in MODES:
            with patch.object(score, 'estimate', side_effect=poses), patch.object(
                    score, '_planner', side_effect=proposals) as planner:
                _, _, actions, status = score._replay(rgb, rgb, None, None, goal, mode, None, (), impulses)
            self.assertEqual(status, 'budget')
            np.testing.assert_array_equal(actions, [CMD, CMD+.01, CMD+.02])
            for k, call in enumerate(planner.call_args_list):
                pose, target, remaining, model, cells, policy, history = call.args
                np.testing.assert_array_equal(pose, poses[k])
                self.assertEqual((remaining, model, cells, policy, len(history)), (3-k, None, (), mode, k))
                for i, (before, command, after, impulse) in enumerate(history):
                    np.testing.assert_array_equal(before, poses[i])
                    np.testing.assert_array_equal(command, actions[i])
                    np.testing.assert_array_equal(after, poses[i+1])
                    self.assertEqual(impulse, impulses[i])

    def test_canonical_scan_is_separated_and_matches_all_tiles(self):
        # Ideal pinhole RGB-D from the same overhead intrinsics as the live bench.
        K = np.array([[640., 0., 319.5], [0., 640., 179.5], [0., 0., 1.]])
        T = np.diag([1., -1., -1., 1.])
        T[:3, 3] = [.62, 0., .92]
        distance = T[2, 3]-FLOOR-HEIGHT
        v, u = np.indices((360, 640))
        x = T[0, 3]+distance*(u-K[0, 2])/K[0, 0]
        y = T[1, 3]-distance*(v-K[1, 2])/K[1, 1]
        for key in ('dev', 'low', 'high'):
            depth = np.full(x.shape, distance+HEIGHT)
            rgb = np.zeros(x.shape+(3,), np.uint8)
            layout = arm_layout(key)
            colors = ([250, 220, 10], [230, 50, 40], [40, 210, 50])
            for ox, cells, color in zip((.385, .52, .655), layout, colors):
                for dx, dy in cells:
                    use = (abs(x-ox-dx) <= CELL/2) & (abs(y-dy) <= CELL/2)
                    self.assertFalse((rgb[use] > 0).any())
                    depth[use] = distance
                    rgb[use] = color
            recovered = scan(rgb, depth, K, T)
            for actual, expected in zip(recovered, layout):
                np.testing.assert_allclose(actual, expected, atol=1.e-6)

    def test_contact_is_target_specific_and_glancing_requires_incoming_motion(self):
        state = np.zeros((3, 3, 13))
        state[:, 1, 0] = .05
        impulses = np.zeros((3, 3, 3))
        impulses[0, 1, 2] = impulses[0, 2, 1] = .17
        self.assertFalse(score._contact(state, impulses)['pair_contact'])
        impulses[1, 0, 1] = impulses[1, 1, 0] = .12
        for v in [[0., 0.], [-.1, .2], [.001, .002]]:
            state[1, 0, 7:9] = v
            data = score._contact(state, impulses)
            self.assertTrue(data['pair_contact'])
            self.assertFalse(data['glancing'])
            self.assertIsNone(data['incidence_deg'])
        state[1, 0, 7:9] = [.1, .1]
        data = score._contact(state, impulses)
        self.assertTrue(data['glancing'])
        self.assertAlmostEqual(data['incidence_deg'], 45.)
        self.assertAlmostEqual(data['target_pair_Ns'], .12)

    def test_turn_and_endpoint_errors_ignore_quaternion_sign(self):
        state = np.zeros((3, 3, 13))
        state[:, :, 6] = 1.
        state[2, 0, 3:7] = Rotation.from_euler('z', 100., degrees=True).as_quat()
        predicted = state[2, 0, :7].copy()
        predicted[3:] = -Rotation.from_euler('z', 85., degrees=True).as_quat()
        predicted[:3] += [.003, 0., .004]
        z = dict(ticks=[0, 2], state=state, contact=np.zeros((2, 3, 3)))
        sensor = {}
        score._stroke(sensor, dict(predicted=[[predicted]]), z, 0)
        self.assertAlmostEqual(sensor['predicted_target_xyz_mm'], 5.)
        self.assertAlmostEqual(sensor['predicted_target_xy_mm'], 3.)
        self.assertAlmostEqual(sensor['predicted_target_angle_deg'], 15.)
        self.assertAlmostEqual(sensor['predicted_turn_deg'], 85.)
        self.assertAlmostEqual(sensor['measured_turn_deg'], 100.)
        self.assertEqual(sensor['measured_target_pose'], state[2, 0, :7].tolist())
        self.assertEqual(score._errors([sensor])['strokes'], 1)
        self.assertIsNone(score._errors([])['predicted_target_angle_deg'])

    def test_paired_forecasts_resample_layouts_and_respect_early_stops(self):
        records = []
        for first, second in [([10., 5.], [3., 2.]), ([2., 500.], [4.]), ([3.], [])]:
            actions = {'v20': [CMD]*len(first), 'orient': [CMD]*len(second)}
            row = {}
            for m, values in [('v20', first), ('orient', second)]:
                sensors = [dict(predicted_target_angle_deg=x, predicted_target_xyz_mm=2*x)
                           for x in values]
                row[m] = dict(final_mm=3., final_angle_deg=5., sensors=sensors)
            row['paired'] = {'v20_vs_orient': score._pair('v20', 'orient', row, actions)}
            records.append(row)
        result = score._contrast(records, 'v20', 'orient')
        self.assertEqual(result['common_strokes'], 3)
        self.assertEqual(result['forecast_angle_delta_deg']['layouts'], 2)
        self.assertEqual(result['forecast_angle_delta_deg']['mean'], 1.5)
        self.assertEqual(result['forecast_xyz_delta_mm']['mean'], 3.)
        self.assertEqual(result['final_angle_delta_deg']['layouts'], 3)

    def test_pool_recomputes_all_six_pairs_and_keeps_early_stops(self):
        cohorts = {}
        for split, valid, mean in [('low', 12, 4.), ('high', 24, 1.)]:
            records = []
            for i in range(6):
                results = {m: dict(final_mm=i+10.-j, status='planner stop', planner_calls=1, sensors=[],
                                   changed_vs_initial=0, total_turn_deg=0., final_angle_deg=0.,
                                   **score._updates([], PROPS))
                           for j, m in enumerate(MODES)}
                actions = {m: np.empty((0, 5)) for m in MODES}
                paired = {f'{a}_vs_{b}': score._pair(a, b, results, actions) for a, b in score.COMPARISONS}
                records.append(dict(case=i, paired=paired, **results))
            vision = dict(valid=valid, total=30, mean_xyz_mm=mean, max_xyz_mm=mean+1,
                          mean_angle_deg=mean, max_angle_deg=mean+1)
            cohorts[split] = score._summarize(split, 'same', 'scan', {}, records, vision)
            cohorts[split]['v20_sha256'] = 'baseline'
        both = score._combine(cohorts)
        self.assertEqual(len(both['paired']), 6)
        self.assertEqual(both['paired']['v20_vs_orient']['wins'], 12)
        self.assertEqual(both['paired']['v20_vs_orient']['improvement_mm'], 3.)
        self.assertEqual(both['paired']['v20_vs_orient']['comparable_first'], 0)
        self.assertEqual(both['orient']['stopped'], 12)
        self.assertEqual(both['v20']['after_second']['mass_estimates'], 0)
        self.assertEqual(both['cases'][6]['source_case'], 0)
        self.assertEqual(both['cases'][6]['split'], 'high')
        self.assertEqual(both['vision']['mean_xyz_mm'], 2.)
        self.assertEqual(both['vision']['max_angle_deg'], 5.)
        json.dumps(both, allow_nan=False)
        self.assertEqual(both['orient']['glancing']['strokes'], 0)
        cohorts['high']['v20_sha256'] = 'different'
        with self.assertRaises(ValueError):
            score._combine(cohorts)


if __name__ == '__main__':
    unittest.main()
